from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LabelOntology:
    name: str
    description: str
    classes: tuple[str, ...]
    source_datasets: tuple[str, ...]
    label_quality: str
    is_multilabel: bool = False

    def __post_init__(self):
        assert self.label_quality in (
            "gold",
            "silver",
            "weak",
        ), f"label_quality must be gold/silver/weak, got '{self.label_quality}'"
        assert len(set(self.classes)) == len(self.classes), (
            f"duplicate classes in ontology '{self.name}'"
        )
        assert len(self.classes) > 0, f"empty classes in ontology '{self.name}'"

    @property
    def num_classes(self) -> int:
        return len(self.classes)


# ---------------------------------------------------------------------------
# Beat classification schemas
# ---------------------------------------------------------------------------

BEAT_SCHEMA_REGISTRY: dict[str, LabelOntology] = {
    "AHA7": LabelOntology(
        name="AHA7",
        description="7-class AHA beat classification (N/V/F/E/P/Q/O)",
        classes=("N", "V", "F", "E", "P", "Q", "O"),
        source_datasets=("mitdb",),
        label_quality="gold",
    ),
    "MIT16": LabelOntology(
        name="MIT16",
        description="Raw 16 MIT-BIH annotation codes",
        classes=(
            "N",
            "L",
            "R",
            "A",
            "a",
            "J",
            "S",
            "V",
            "F",
            "e",
            "j",
            "E",
            "P",
            "f",
            "Q",
            "?",
        ),
        source_datasets=("mitdb",),
        label_quality="gold",
    ),
}

# ---------------------------------------------------------------------------
# Rhythm classification schemas
# ---------------------------------------------------------------------------

RHYTHM_SCHEMA_REGISTRY: dict[str, LabelOntology] = {
    "MITDB_RHYTHM": LabelOntology(
        name="MITDB_RHYTHM",
        description="MIT-BIH rhythm annotations",
        classes=("N", "AF", "AFL", "VT", "SVT", "B", "T", "P", "BI", "BII", "BIII"),
        source_datasets=("mitdb",),
        label_quality="gold",
    ),
    "LUDB_RHYTHM": LabelOntology(
        name="LUDB_RHYTHM",
        description="LUDB rhythm types from CSV",
        classes=(
            "Sinus rhythm",
            "Sinus bradycardia",
            "Atrial fibrillation",
            "Atrial flutter",
            "Sinus tachycardia",
            "Sinus arrhythmia",
            "Irregular sinus rhythm",
            "Wandering atrial pacemaker",
        ),
        source_datasets=("ludb",),
        label_quality="silver",
    ),
    "CHAPMAN_RHYTHM": LabelOntology(
        name="CHAPMAN_RHYTHM",
        description="Chapman rhythm diagnoses from SNOMED-CT",
        classes=(
            "SR",
            "AFIB",
            "AF",
            "ST",
            "SB",
            "SVT",
            "AT",
            "AVNRT",
            "AVRT",
            "SA",
            "SAAWR",
        ),
        source_datasets=("chapman",),
        label_quality="gold",
    ),
}

# ---------------------------------------------------------------------------
# Diagnosis schemas
# ---------------------------------------------------------------------------

DIAGNOSIS_SCHEMA_REGISTRY: dict[str, LabelOntology] = {
    "SCP": LabelOntology(
        name="SCP",
        description="SCP-ECG diagnostic statements (71 codes from PTB-XL)",
        classes=(
            "NDT", "NST_", "DIG", "LNGQT", "NORM", "IMI", "ASMI", "LVH",
            "LAFB", "ISC_", "IRBBB", "1AVB", "IVCD", "ISCAL", "CRBBB",
            "CLBBB", "ILMI", "LAO/LAE", "AMI", "ALMI", "ISCIN", "INJAS",
            "LMI", "ISCIL", "LPFB", "ISCAS", "INJAL", "ISCLA", "RVH",
            "ANEUR", "RAO/RAE", "EL", "WPW", "ILBBB", "IPLMI", "ISCAN",
            "IPMI", "SEHYP", "INJIN", "INJLA", "PMI", "3AVB", "INJIL",
            "2AVB", "ABQRS", "PVC", "STD_", "VCLVH", "QWAVE", "LOWT",
            "NT_", "PAC", "LPR", "INVT", "LVOLT", "HVOLT", "TAB_",
            "STE_", "PRC(S)", "SR", "AFIB", "STACH", "SARRH", "SBRAD",
            "PACE", "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU",
        ),
        source_datasets=("ptbxl",),
        label_quality="gold",
        is_multilabel=True,
    ),
    "CHAPMAN_SNOMED": LabelOntology(
        name="CHAPMAN_SNOMED",
        description="Chapman/Shaoxing SNOMED-CT diagnosis codes",
        classes=(
            "1AVB",
            "2AVB",
            "2AVB1",
            "2AVB2",
            "3AVB",
            "ABI",
            "ALS",
            "APB",
            "AQW",
            "ARS",
            "AVB",
            "CCR",
            "CR",
            "ERV",
            "FQRS",
            "IDC",
            "IVB",
            "JEB",
            "JPT",
            "LBBB",
            "LBBBB",
            "LFBBB",
            "LVH",
            "LVQRSAL",
            "LVQRSCL",
            "LVQRSLL",
            "MI",
            "MIBW",
            "MIFW",
            "MILW",
            "MISW",
            "PRIE",
            "PWC",
            "QTIE",
            "RAH",
            "RBBB",
            "RVH",
            "STDD",
            "STE",
            "STTC",
            "STTU",
            "TWC",
            "TWO",
            "UW",
            "VB",
            "VEB",
            "VFW",
            "VPB",
            "VPE",
            "VET",
            "WAVN",
            "WPW",
            "SB",
            "SR",
            "AFIB",
            "ST",
            "SA",
            "AF",
            "SVT",
            "AT",
            "AVNRT",
            "AVRT",
            "SAAWR",
        ),
        source_datasets=("chapman",),
        label_quality="gold",
        is_multilabel=True,
    ),
    "PTB_BINARY": LabelOntology(
        name="PTB_BINARY",
        description="PTB diagnostic database (MI vs Healthy)",
        classes=("Healthy", "Myocardial Infarction"),
        source_datasets=("ptb",),
        label_quality="gold",
        is_multilabel=False,
    ),
    "LUDB_FREETEXT": LabelOntology(
        name="LUDB_FREETEXT",
        description="LUDB free-text diagnostic statements (EXPERIMENTAL)",
        classes=("experimental",),
        source_datasets=("ludb",),
        label_quality="weak",
        is_multilabel=True,
    ),
}
