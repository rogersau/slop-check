# How local C2PA evidence is interpreted

The local report describes what the signed record says. It does not turn a
provenance record into a claim about who made the image or into a pixel-based
AI detector.

- The parser reads only the SDK's `active_manifest` label. If that label is
  missing or does not name a manifest in the returned store, the record is
  incomplete; it never falls back to the first object in the manifest map.
- When the SDK provides `validation_results.activeManifest`, the report uses
  only its success, informational, and failure groups. The older aggregate
  `validation_status` list is used only when that scoped result is unavailable,
  because it may include failures from an ingredient rather than the active
  image record.
- AI scope comes from an exact, signed `digitalSourceType`: trained algorithmic
  media is generation, composite or algorithmically enhanced media is an edit,
  and capture source types are capture evidence. Multiple action entries remain
  separate findings so a capture, edit, and generation history cannot be
  silently collapsed into one scope.
- For `c2pa.actions.v2`, source types are resolved from a wildcard template,
  then matching templates in declaration order, then an explicit action field.
  Actions are displayed in the order recorded; that order alone does not prove
  chronology.
- An ingredient is treated as AI-related only when its own direct
  `digitalSourceType` exactly matches a supported AI source type. Descriptions,
  titles, and arbitrary `data_types` text are descriptive metadata, so words
  such as “algorithmic” do not create AI evidence. When an ingredient points to
  another manifest, this local check reports the history as incomplete rather
  than fetching or pretending to validate it.
- The SDK's `Trusted` state is retained only when an active manifest is present
  and no failure status contradicts it. Hard validation failures become
  invalid; a signer that is merely untrusted remains valid but untrusted; an
  unknown or missing validation result remains incomplete.
- A signature timestamp records when the record was signed. It is not treated
  as the image's creation or generation time, so finding timestamps remain
  unknown unless a separate supported generation timestamp is available.

These boundaries follow the C2PA specification's active-manifest, ingredient,
digital-source-type, and validation rules:

- [C2PA Technical Specification 2.3](https://spec.c2pa.org/specifications/specifications/2.3/specs/C2PA_Specification)
- [C2PA Technical Specification 2.4](https://spec.c2pa.org/specifications/specifications/2.4/specs/C2PA_Specification.html)
- [Content Authenticity Initiative C2PA Web SDK](https://opensource.contentauthenticity.org/docs/sdk-repos/c2pa-js/packages/c2pa-web/)
