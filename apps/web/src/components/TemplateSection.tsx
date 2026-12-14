import { API } from "../lib/api";

export function TemplateSection({ template }: { template: any }) {
  return (
    <section className="card">
      <h2><span className="step">5</span>Template ready</h2>
      <p>Template #{template.id} · {template.regions?.length} regions · {Object.keys(template.number_to_color || {}).length} colors</p>
      <img className="preview" src={`${API}${template.urls.export}`} alt="Template export" />
      <p><a href={`${API}${template.urls.label}`} download="label.png">Download RGB label raster</a></p>
    </section>
  );
}
