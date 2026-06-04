# Dataset Intake Audit Template

Use this template for every new dataset before first use.

```markdown
# Dataset Intake Audit: {Dataset Name}

## Identity

- **Name:**
- **Version:**
- **Source:**
- **License:**
- **Modality:**
- **Access:** (Open / Credentialed / Restricted)

## Statistics

- **Records:**
- **Subjects:**
- **ECGs/subject:**
- **Fs:**
- **Leads:**
- **Duration:**
- **Annotations:**
- **Label types:**

## Quality Assessment

- [ ] File integrity verified (tree hash)
- [ ] Annotation consistency checked
- [ ] Missing values identified
- [ ] Sampling rate verified against documentation
- [ ] Lead configuration verified

## Leakage Risk

- [ ] Patient IDs available?
- [ ] Subject-level splitting possible?
- [ ] Cross-dataset patient overlap possible?
- [ ] Official splits exist? Are they patient-disjoint?

## Integration

- **Integration status:** (Not started / In progress / Complete / Excluded)
- **Loader status:** (None / Needs fixes / Ready)
- **Foundation role:** (SSL / Supervised / External eval / None)
- **Eval role:**

## Known Limitations

## Decision

- [ ] Approved for use
- [ ] Approved with restrictions (document below)
- [ ] Rejected (document rationale below)

## Rationale

## Artifacts
```
