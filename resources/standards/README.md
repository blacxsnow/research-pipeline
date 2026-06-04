# Standards — Knowledge Repository

Reference information about file formats, ontologies, and conventions.

## File Formats

| Format | Use | Notes |
|--------|-----|-------|
| WFDB (.hea, .dat) | ECG storage | PhysioNet standard |
| .pt | PyTorch checkpoint | state_dict only |
| JSON | Results and metadata | Human-readable audit output |
| YAML | Configuration and registry | Structured, version-controlled |

## Ontologies

| Ontology | Domain | Notes |
|----------|--------|-------|
| SCP-ECG | ECG diagnosis codes | PTB-XL primary ontology |
| SNOMED-CT | Clinical terminology | Chapman uses SNOMED for diagnosis |
| AHA7 | Beat classification | MITDB/INCAR standard mapping |
| MITDB_RHYTHM | Rhythm labels | MITDB-specific rhythm ontology |
