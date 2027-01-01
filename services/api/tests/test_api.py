import json
import cv2
import numpy as np
from fastapi.testclient import TestClient

from conftest import drain_queue
from pbs_spike.synth import generate_sample

from pbs_api import service


def _canvas_bytes() -> bytes:
    photo, _ = generate_sample("api-test", width=900, height=1200, grid=(4, 5), num_colors=12, seed=9)
    ok, encoded = cv2.imencode(".jpg", photo)
    assert ok
    return encoded.tobytes()


def upload_canvas(client: TestClient) -> dict:
    project = client.post("/v1/projects", json={"title": "Test kit"}).json()
    response = client.post(
        f"/v1/projects/{project['id']}/scans",
        files={"file": ("canvas.jpg", _canvas_bytes(), "image/jpeg")},
    )
    assert response.status_code == 202, response.text
    return response.json()


def ready_scan(client: TestClient) -> dict:
    scan = upload_canvas(client)
    assert scan["status"] == "queued"
    assert drain_queue(client) == 1
    ready = client.get(f"/v1/scans/{scan['id']}").json()
    assert ready["status"] == "ready", ready
    return ready


def test_full_scan_to_template_flow(client: TestClient):
    assert client.get("/").status_code == 200
    assert client.get("/healthz").json() == {"ok": True}
    readyz = client.get("/readyz")
    assert readyz.status_code == 200
    ready_body = readyz.json()
    assert ready_body["ok"] is True
    assert ready_body["checks"]["db"]["ok"] is True
    assert ready_body["checks"]["migrations"]["ok"] is True

    health = client.get("/v1/health")
    assert health.status_code == 200
    health_body = health.json()
    assert health_body["ok"] is True
    assert health_body["ready"] is True

    scan = ready_scan(client)
    assert scan["regions_total"] == 20
    assert scan["quality"]["quad_detected"] is True

    project_detail = client.get(f"/v1/projects/{scan['project_id']}").json()
    assert len(project_detail["scans"]) == 1
    listed = project_detail["scans"][0]
    assert listed["status"] == "ready"
    assert listed["regions_total"] == 20
    assert listed["regions_needs_review"] == scan["regions_needs_review"]
    assert listed["source_name"] == "canvas.jpg"
    assert listed["template_id"] is None

    rectified = client.get(f"/v1/scans/{scan['id']}/rectified.png")
    assert rectified.status_code == 200
    assert client.get(f"/v1/scans/{scan['id']}/label.png").status_code == 200
    assert client.get(f"/v1/scans/{scan['id']}/outline.png").status_code == 200

    regions_payload = client.get(f"/v1/scans/{scan['id']}/regions").json()
    sample = next(r for r in regions_payload["regions"] if r["polygon"])
    # Use centroid as a stable point inside the region.
    x, y = [int(round(v)) for v in sample["centroid"]]
    picked = client.get(f"/v1/scans/{scan['id']}/region-at", params={"x": x, "y": y}).json()
    assert picked["raster_id"] == sample["raster_id"]
    assert picked["region"]["id"] == sample["id"]
    outside = client.get(f"/v1/scans/{scan['id']}/region-at", params={"x": -1, "y": -1}).json()
    assert outside["region"] is None

    clusters = client.get(f"/v1/scans/{scan['id']}/clusters").json()["clusters"]
    assert len(clusters) == 1
    assert clusters[0]["id"] == 0 and clusters[0]["needs_review"]
    assert clusters[0]["size"] >= 15
    assert client.get(clusters[0]["medoid_url"]).status_code == 200

    relabel = client.patch(
        f"/v1/scans/{scan['id']}/clusters/0", json={"label": 1}
    )
    assert relabel.status_code == 200, relabel.text

    regions = client.get(f"/v1/scans/{scan['id']}/regions").json()
    # Tokens cover most regions; the rest need a manual number from the UI.
    for region in regions["regions"]:
        if region["needs_review"]:
            client.patch(
                f"/v1/scans/{scan['id']}/regions/{region['id']}", json={"label": 1}
            )
    regions = client.get(f"/v1/scans/{scan['id']}/regions").json()
    assert regions["needs_review"] == 0
    assert {r["number"] for r in regions["regions"]} == {1}
    assert regions["numbers"] == [{"number": 1, "count": 20}]

    # Make sure a manual region number exists even when tokens cover every
    # region; only hand corrections survive the token relabel below.
    first_region = regions["regions"][0]
    manual_region = regions["regions"][1]
    assert client.patch(
        f"/v1/scans/{scan['id']}/regions/{manual_region['id']}", json={"label": 1}
    ).status_code == 200

    # A hand correction is preserved when tokens are relabelled again.
    patched = client.patch(
        f"/v1/scans/{scan['id']}/regions/{first_region['id']}", json={"label": 2}
    )
    assert patched.status_code == 200
    assert client.patch(
        f"/v1/scans/{scan['id']}/clusters/1", json={"label": 3}
    ).status_code == 200
    regions = client.get(f"/v1/scans/{scan['id']}/regions").json()["regions"]
    by_id = {r["id"]: r for r in regions}
    assert by_id[first_region["id"]]["number"] == 2
    assert {r["number"] for r in regions} == {1, 2, 3}

    finalized = client.post(f"/v1/scans/{scan['id']}/finalize")
    assert finalized.status_code == 201, finalized.text
    template = finalized.json()
    assert set(template["number_to_color"]) == {"1", "2", "3"}
    assigned = list(template["number_to_color"].values())
    assert len(set(assigned)) == 3
    assert all(c == c.upper() and service.HEX_RE.match(c) for c in assigned)
    assert len(template["regions"]) == 20
    assert client.get(template["urls"]["label"]).status_code == 200
    assert client.get(template["urls"]["outline"]).status_code == 200
    assert client.get(f"/v1/projects/{scan['project_id']}").json()["scans"][0]["template_id"] == template["id"]

    export = client.get(template["urls"]["export"])
    assert export.status_code == 200
    image = cv2.imdecode(np.frombuffer(export.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    colors = {tuple(int(v) for v in pixel[::-1]) for pixel in np.unique(image.reshape(-1, 3), axis=0)}
    for hex_color in assigned:
        rgb = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
        assert rgb in colors

    label = cv2.imdecode(
        np.frombuffer(client.get(template["urls"]["label"]).content, np.uint8),
        cv2.IMREAD_COLOR,
    )
    ids = {int(v) for v in np.unique(label[:, :, 2])} - {0}  # cv2 BGR: R is channel 2
    assert ids == {r["raster_id"] for r in template["regions"]}


class _FakeOCR:
    name = "fake"

    def suggest_image(self, image):
        return []

    def suggest_boxes(self, image, boxes):
        # Calibrate on the probed batch so the stub does not depend on the
        # canvas JPEG round-trip widening boxes: 2-glyph labels are roughly
        # twice as wide as 1-glyph labels, and the recognizer rejects a
        # single-digit read for a 2-glyph box.
        widths = [float(box[2]) - float(box[0]) for box in boxes]
        if not widths:
            return []
        single_width = float(np.median(widths))
        return [
            (55, 0.95) if width > 1.5 * max(single_width, 1.0) else (5, 0.95)
            for width in widths
        ]


def test_ocr_suggestions_seed_confirmed_clusters(client: TestClient):
    client.app.state.worker._ocr = _FakeOCR()
    scan = ready_scan(client)
    clusters = client.get(f"/v1/scans/{scan['id']}/clusters").json()["clusters"]
    by_id = {cluster["id"]: cluster for cluster in clusters}
    assert set(by_id) == {5, 55}
    assert by_id[5]["label"] == 5
    assert by_id[55]["label"] == 55
    assert all(cluster["needs_review"] is False for cluster in clusters)
    assert by_id[5]["size"] >= 15
    regions = client.get(f"/v1/scans/{scan['id']}/regions").json()
    assert {n["number"] for n in regions["numbers"]} == {5, 55}


def test_token_relabel_and_preset_palette(client: TestClient):
    scan = ready_scan(client)
    clusters = client.get(f"/v1/scans/{scan['id']}/clusters").json()["clusters"]
    token_id = clusters[0]["tokens"][0]["id"]
    patched_token = client.patch(
        f"/v1/scans/{scan['id']}/tokens/{token_id}", json={"label": 7}
    )
    assert patched_token.status_code == 200
    token_body = patched_token.json()
    assert token_body["label"] == 7
    assert token_body["label_source"] == "manual"
    assert token_body["label_state"] == "manual"
    clusters_after = client.get(f"/v1/scans/{scan['id']}/clusters").json()["clusters"]
    manual_cluster = next(c for c in clusters_after if c["id"] == 7)
    assert manual_cluster["label_manual_count"] >= 1

    patched = client.post(
        f"/v1/scans/{scan['id']}/palette", json={"paletteId": "acrylic-24"}
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["name"] == "Acrylic 24 (starter)"
    assert patched.json()["entries"]["7"]["hex"].startswith("#")

    with client.app.state.db.connect() as conn:
        corrections = conn.execute("SELECT COUNT(*) AS n FROM corrections").fetchone()["n"]
    assert corrections == 0


def test_numbers_above_24_are_accepted(client: TestClient):
    scan = ready_scan(client)
    scan_id = scan["id"]

    assert client.patch(
        f"/v1/scans/{scan_id}/clusters/0", json={"label": 30}
    ).status_code == 200
    clusters = client.get(f"/v1/scans/{scan_id}/clusters").json()["clusters"]
    token_id = next(c for c in clusters if c["label"] == 30)["tokens"][0]["id"]
    assert client.patch(
        f"/v1/scans/{scan_id}/tokens/{token_id}", json={"label": 42}
    ).status_code == 200
    regions = client.get(f"/v1/scans/{scan_id}/regions").json()["regions"]
    assert client.patch(
        f"/v1/scans/{scan_id}/regions/{regions[0]['id']}", json={"label": 99}
    ).status_code == 200

    palette = client.post(
        f"/v1/scans/{scan_id}/palette",
        json={"entries": {"30": "#123456", "42": "#ABCDEF", "99": "#00FF00"}},
    )
    assert palette.status_code == 200, palette.text
    assert palette.json()["entries"]["99"]["hex"] == "#00FF00"

    assert client.patch(
        f"/v1/scans/{scan_id}/clusters/0", json={"label": 100}
    ).status_code == 422
    assert client.post(
        f"/v1/scans/{scan_id}/palette", json={"entries": {"100": "#123456"}}
    ).status_code == 409


def test_finalize_assigns_random_colors_automatically(client: TestClient, monkeypatch):
    scan = ready_scan(client)
    scan_id = scan["id"]
    assert client.patch(f"/v1/scans/{scan_id}/clusters/0", json={"label": 12}).status_code == 200
    regions = client.get(f"/v1/scans/{scan_id}/regions").json()["regions"]
    for region in regions:
        if region["needs_review"]:
            assert client.patch(
                f"/v1/scans/{scan_id}/regions/{region['id']}", json={"label": 12}
            ).status_code == 200
    assert client.patch(
        f"/v1/scans/{scan_id}/regions/{regions[0]['id']}", json={"label": 1}
    ).status_code == 200

    # A legacy saved palette must not override the generated colors.
    assert client.post(
        f"/v1/scans/{scan_id}/palette", json={"entries": {"1": "#FF0000", "12": "#00FF00"}}
    ).status_code == 200

    called_with: list[list[int]] = []
    real_generator = service.generate_random_colors

    def spy(numbers: list[int]) -> dict[str, str]:
        called_with.append(numbers)
        return real_generator(numbers)

    monkeypatch.setattr(service, "generate_random_colors", spy)
    finalized = client.post(f"/v1/scans/{scan_id}/finalize")
    assert finalized.status_code == 201, finalized.text
    assert called_with == [[1, 12]]
    colors = finalized.json()["number_to_color"]
    assert set(colors) == {"1", "12"}
    assert len(set(colors.values())) == 2
    assert colors["12"] != "#00FF00"

    generated = real_generator(list(range(1, 100)))
    assert len(set(generated.values())) == 99
    assert all(v == v.upper() and service.HEX_RE.match(v) for v in generated.values())


def test_template_color_shuffle_and_pick(client: TestClient):
    template = _finalized_template(client)
    template_id = template["id"]
    original = dict(template["number_to_color"])
    assert set(original) == {"1"}

    # Set a specific color for number 1.
    picked = client.patch(
        f"/v1/templates/{template_id}/colors/1", json={"color_hex": "#3366aa"}
    )
    assert picked.status_code == 200, picked.text
    body = picked.json()
    assert body["number_to_color"]["1"] == "#3366AA"

    # Existing fills are recolored when the number's color changes.
    region_id = template["regions"][0]["id"]
    assert client.put(
        f"/v1/templates/{template_id}/fills",
        json={"fills": [{"region_id": region_id, "color_hex": "#3366AA"}]},
    ).status_code == 200
    repicked = client.patch(
        f"/v1/templates/{template_id}/colors/1", json={"color_hex": "#00ff00"}
    ).json()
    fills = {f["region_id"]: f["color_hex"] for f in repicked["fills"]}
    assert fills[region_id] == "#00FF00"
    assert repicked["regions"][0]["target_color_hex"] == "#00FF00"

    # Shuffle regenerates colors (persisted) and keeps fills consistent.
    shuffled = client.post(f"/v1/templates/{template_id}/colors/shuffle")
    assert shuffled.status_code == 200, shuffled.text
    shuffled_body = shuffled.json()
    assert set(shuffled_body["number_to_color"]) == {"1"}
    new_color = shuffled_body["number_to_color"]["1"]
    assert service.HEX_RE.match(new_color)
    fills_after = {f["region_id"]: f["color_hex"] for f in shuffled_body["fills"]}
    assert fills_after[region_id] == new_color

    # Validation / unknown number.
    assert client.patch(
        f"/v1/templates/{template_id}/colors/999", json={"color_hex": "#112233"}
    ).status_code == 404
    assert client.patch(
        f"/v1/templates/{template_id}/colors/1", json={"color_hex": "blue"}
    ).status_code == 422


def test_invalid_upload_fails_the_job(client: TestClient):
    project = client.post("/v1/projects", json={"title": "Broken"}).json()
    response = client.post(
        f"/v1/projects/{project['id']}/scans",
        files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
    )
    assert response.status_code == 202
    scan_id = response.json()["id"]
    assert drain_queue(client) == 1
    failed = client.get(f"/v1/scans/{scan_id}").json()
    assert failed["status"] == "failed"
    assert "cannot read image" in failed["error"]
    assert client.get(f"/v1/scans/{scan_id}/clusters").json()["clusters"] == []


def test_validation_errors(client: TestClient):
    project = client.post("/v1/projects", json={"title": "V"}).json()
    bad_type = client.post(
        f"/v1/projects/{project['id']}/scans",
        files={"file": ("notes.txt", b"text", "text/plain")},
    )
    assert bad_type.status_code == 415

    scan = upload_canvas(client)
    bad_palette = client.post(
        f"/v1/scans/{scan['id']}/palette", json={"entries": {"1": "not-a-hex"}}
    )
    assert bad_palette.status_code == 409
    bad_label = client.patch(
        f"/v1/scans/{scan['id']}/clusters/0", json={"label": 100}
    )
    assert bad_label.status_code == 422
    with client.app.state.db.connect() as conn:
        assert service.get_scan(conn, scan["id"])["status"] == "queued"

def test_readyz_reports_not_ready_when_db_unavailable(client: TestClient):
    db = client.app.state.db

    def boom():
        raise RuntimeError("db down")

    db.ping = boom  # type: ignore[method-assign]
    response = client.get("/readyz")
    assert response.status_code == 503
    body = response.json()
    assert body["ok"] is False
    assert body["checks"]["db"]["ok"] is False
    assert "db down" in body["checks"]["db"]["error"]


def test_readyz_reports_pending_migrations(client: TestClient):
    db = client.app.state.db

    db.migration_status = lambda: {  # type: ignore[method-assign]
        "ok": False,
        "mode": "alembic",
        "current": [],
        "heads": ["0001_initial_schema"],
        "pending": ["0001_initial_schema"],
    }
    response = client.get("/readyz")
    assert response.status_code == 503
    body = response.json()
    assert body["ok"] is False
    assert body["checks"]["migrations"]["pending"] == ["0001_initial_schema"]

def test_upload_scan_accepts_manual_quad(client: TestClient):
    project = client.post("/v1/projects", json={"title": "quad"}).json()
    quad = [[10, 10], [630, 10], [630, 470], [10, 470]]
    response = client.post(
        f"/v1/projects/{project['id']}/scans?quad={json.dumps(quad)}",
        files={"file": ("canvas.jpg", _canvas_bytes(), "image/jpeg")},
    )
    assert response.status_code == 202, response.text
    scan = response.json()
    assert scan["requested_quad"] == [[10.0, 10.0], [630.0, 10.0], [630.0, 470.0], [10.0, 470.0]]

    assert drain_queue(client) == 1
    ready = client.get(f"/v1/scans/{scan['id']}").json()
    assert ready["status"] == "ready"
    assert ready["quality"]["quad_source"] == "manual"
    assert ready["quad"] == [[10.0, 10.0], [630.0, 10.0], [630.0, 470.0], [10.0, 470.0]]


def test_upload_scan_accepts_manual_quad_form_field(client: TestClient):
    project = client.post("/v1/projects", json={"title": "quad-form"}).json()
    # Older browser clients sent corner objects ({x, y}); keep accepting them.
    quad = [
        {"x": 15, "y": 20},
        {"x": 620, "y": 25},
        {"x": 615, "y": 460},
        {"x": 20, "y": 455},
    ]
    response = client.post(
        f"/v1/projects/{project['id']}/scans",
        data={"quad": json.dumps(quad)},
        files={"file": ("canvas.jpg", _canvas_bytes(), "image/jpeg")},
    )
    assert response.status_code == 202, response.text
    scan = response.json()
    assert scan["requested_quad"] == [[15.0, 20.0], [620.0, 25.0], [615.0, 460.0], [20.0, 455.0]]

    assert drain_queue(client) == 1
    ready = client.get(f"/v1/scans/{scan['id']}").json()
    assert ready["status"] == "ready"
    assert ready["quality"]["quad_source"] == "manual"
    assert ready["quad"] == [[15.0, 20.0], [620.0, 25.0], [615.0, 460.0], [20.0, 455.0]]


def test_upload_scan_rejects_invalid_quad(client: TestClient):
    project = client.post("/v1/projects", json={"title": "bad quad"}).json()
    response = client.post(
        f"/v1/projects/{project['id']}/scans?quad={json.dumps([[1,2],[3,4]])}",
        files={"file": ("canvas.jpg", _canvas_bytes(), "image/jpeg")},
    )
    assert response.status_code == 422
    assert "4" in response.json()["detail"]


def _finalized_template(client: TestClient) -> dict:
    scan = ready_scan(client)
    assert client.patch(f"/v1/scans/{scan['id']}/clusters/0", json={"label": 1}).status_code == 200
    regions = client.get(f"/v1/scans/{scan['id']}/regions").json()["regions"]
    for region in regions:
        if region["needs_review"]:
            assert client.patch(
                f"/v1/scans/{scan['id']}/regions/{region['id']}", json={"label": 1}
            ).status_code == 200
    finalized = client.post(f"/v1/scans/{scan['id']}/finalize")
    assert finalized.status_code == 201, finalized.text
    return finalized.json()


def test_delete_scan_cascades_and_removes_artifacts(client: TestClient):
    template = _finalized_template(client)
    scan_id = template["scan_id"]
    template_id = template["id"]
    project_id = client.get(f"/v1/scans/{scan_id}").json()["project_id"]
    storage = client.app.state.storage
    assert storage.path(storage.scan_dir_key(scan_id)).is_dir()
    assert storage.path(storage.template_dir_key(template_id)).is_dir()

    assert client.delete(f"/v1/scans/{scan_id}").status_code == 204
    assert client.get(f"/v1/scans/{scan_id}").status_code == 404
    assert client.get(f"/v1/templates/{template_id}").status_code == 404
    assert client.delete(f"/v1/scans/{scan_id}").status_code == 404
    assert client.get(f"/v1/projects/{project_id}").json()["scans"] == []
    assert not storage.path(storage.scan_dir_key(scan_id)).exists()
    assert not storage.path(storage.template_dir_key(template_id)).exists()
    with client.app.state.db.connect() as conn:
        for table in ("tokens", "regions", "palettes", "templates", "fills"):
            assert conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"] == 0

    queued = upload_canvas(client)
    assert client.delete(f"/v1/scans/{queued['id']}").status_code == 204
    assert drain_queue(client) == 0


def test_template_fills_apply_and_clear(client: TestClient):
    template = _finalized_template(client)
    template_id = template["id"]
    assert template["fills"] == []
    assert template["progress"]["filled_regions"] == 0
    assert template["progress"]["percent"] == 0.0
    assert template["progress"]["by_number"] == [
        {
            "number": 1,
            "color_hex": template["number_to_color"]["1"],
            "total": 20,
            "filled": 0,
            "remaining": 20,
            "done": False,
        }
    ]

    # "Apply color" sends one delta per region sharing the selected number.
    deltas = [
        {"region_id": region["id"], "color_hex": "#ff8800"}
        for region in template["regions"]
    ]
    applied = client.put(f"/v1/templates/{template_id}/fills", json={"fills": deltas})
    assert applied.status_code == 200, applied.text
    body = applied.json()
    assert len(body["fills"]) == 20
    assert all(f["color_hex"] == "#FF8800" for f in body["fills"])
    assert body["progress"]["filled_regions"] == 20
    assert body["progress"]["percent"] == 100.0
    assert body["progress"]["by_number"][0]["done"] is True

    fetched = client.get(f"/v1/templates/{template_id}/fills")
    assert fetched.status_code == 200
    assert fetched.json()["fills"] == body["fills"]

    decorated = client.get(f"/v1/templates/{template_id}").json()
    assert decorated["fills"] == body["fills"]
    assert decorated["progress"] == body["progress"]
    assert all(
        region["filled_color_hex"] == "#FF8800"
        for region in decorated["regions"]
    )

    bad_hex = client.put(
        f"/v1/templates/{template_id}/fills",
        json={"fills": [{"region_id": template["regions"][0]["id"], "color_hex": "red"}]},
    )
    assert bad_hex.status_code == 422
    unknown_region = client.put(
        f"/v1/templates/{template_id}/fills",
        json={"fills": [{"region_id": 99999, "color_hex": "#FF8800"}]},
    )
    assert unknown_region.status_code == 404

    # "Clear" resets the whole canvas.
    cleared = client.delete(f"/v1/templates/{template_id}/fills")
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["fills"] == []
    assert cleared.json()["progress"]["filled_regions"] == 0
    assert client.get(f"/v1/templates/{template_id}").json()["fills"] == []


def test_template_fills_toggle_selected_group(client: TestClient):
    template = _finalized_template(client)
    template_id = template["id"]
    region_ids = [region["id"] for region in template["regions"]]
    color = "#FF8800"
    apply_deltas = [{"region_id": rid, "color_hex": color} for rid in region_ids]
    clear_deltas = [{"region_id": rid, "color_hex": None} for rid in region_ids]

    assert client.put(
        f"/v1/templates/{template_id}/fills", json={"fills": apply_deltas}
    ).status_code == 200

    # Toggling a colored group clears only those regions.
    toggled_off = client.put(
        f"/v1/templates/{template_id}/fills", json={"fills": clear_deltas}
    )
    assert toggled_off.status_code == 200, toggled_off.text
    assert toggled_off.json()["fills"] == []
    assert toggled_off.json()["progress"]["filled_regions"] == 0
    assert toggled_off.json()["progress"]["by_number"][0]["done"] is False

    # Toggling an uncleared group (including partially filled) applies the fill color.
    partial = client.put(
        f"/v1/templates/{template_id}/fills",
        json={"fills": [{"region_id": region_ids[0], "color_hex": color}]},
    )
    assert partial.status_code == 200
    assert partial.json()["progress"]["filled_regions"] == 1

    toggled_on = client.put(
        f"/v1/templates/{template_id}/fills", json={"fills": apply_deltas}
    )
    assert toggled_on.status_code == 200
    assert toggled_on.json()["progress"]["filled_regions"] == len(region_ids)
    assert toggled_on.json()["progress"]["by_number"][0]["done"] is True

    # A single batch can mix fills and clears.
    mixed = client.put(
        f"/v1/templates/{template_id}/fills",
        json={
            "fills": [
                {"region_id": region_ids[0], "color_hex": None},
                {"region_id": region_ids[1], "color_hex": "#112233"},
            ]
        },
    )
    assert mixed.status_code == 200, mixed.text
    assert {f["region_id"]: f["color_hex"] for f in mixed.json()["fills"]} == {
        region_ids[1]: "#112233",
        **{rid: color for rid in region_ids[2:]},
    }

    # color_hex is required; null is only valid for clearing an existing region.
    missing_color = client.put(
        f"/v1/templates/{template_id}/fills",
        json={"fills": [{"region_id": region_ids[0]}]},
    )
    assert missing_color.status_code == 422
    unknown_region = client.put(
        f"/v1/templates/{template_id}/fills",
        json={"fills": [{"region_id": 99999, "color_hex": None}]},
    )
    assert unknown_region.status_code == 404
