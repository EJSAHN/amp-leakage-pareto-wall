"""Step 02: Curate DRAMP 5.0 (general and clinical), GRAMPA, and Hemolytik.

Standardizes canonical 20-amino-acid sequences (4-150 residues), five-part
recorded chemistry-category keys (sequence, C-terminus, N-terminus,
stereochemistry, topology), MIC-family vs. non-MIC endpoints with interval and
censoring bounds, separated hemolysis endpoint classes (HC50 vs. MHC/HC10 vs.
monotonic percentage vs. no-hemolysis dose bounds vs. qualitative notes),
explicit negative toxicity records, structured per-assay [Ref.PMID] publication
years, and microbial taxonomy groups.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime
from amp_stats_lib import (
    AA_SET,
    classify_interval_threshold,
    compute_peptide_descriptors,
    convert_conc_to_uM,
    peptide_mol_weight_da,
)

ROOT = bootstrap_runtime()
DATA_RAW = ROOT / "data_raw"
DATA_CURATED = ROOT / "data_curated"
PROTOCOL = ROOT / "protocol"
DATA_CURATED.mkdir(parents=True, exist_ok=True)


def load_primary_source_corrections() -> tuple[dict[str, Any], str]:
    """Load provenance-bearing primary-source correction/quarantine ledger (raw files untouched)."""
    p = PROTOCOL / "primary_source_corrections.json"
    if not p.exists():
        return {"hemolysis_overrides": {}, "sequence_and_modification_overrides": {}, "target_assay_overrides": []}, ""
    raw_b = p.read_bytes().replace(b"\r\n", b"\n")
    return json.loads(raw_b.decode("utf-8")), hashlib.sha256(raw_b).hexdigest()


# ---------------------------------------------------------------------------
# Origin / source biological-vs-synthetic taxonomy classifier
# ---------------------------------------------------------------------------

def classify_origin(source_str: str, family_str: str = "", name_str: str = "") -> str:
    """Classify peptide origin with word-boundary matching and animal-before-plant precedence."""
    src = str(source_str or "").lower().strip()
    meta = f"{src} {str(family_str or '').lower()} {str(name_str or '').lower()}"

    if re.search(
        r"\b(?:synthetic|phage display|de novo|derived from|artificial|chimeric|designed|"
        r"construct|combinatorial|engineered|library|analog|mutant)\b",
        src,
    ):
        return "Synthetic"
    if re.search(
        r"\b(?:arabidopsis|triticum|zea mays|oryza|solanum|medicago|raphanus|brassica|"
        r"nicotiana|spinacia|pisum|vigna|allium|capsicum|helianthus|hordeum|mirabilis|"
        r"pharbitis|oldenlandia|viola|clitoria|hevea|impatiens|dahlia|aesculus|cicer|"
        r"phaseolus|macadamia|sesamum|amaranthus|phytolacca|picea|pinus|beta vulgaris|"
        r"petunia|lycopersicon|gossypium|glycine max|avena|secale|sorghum|trigonella|"
        r"chassalia|palicourea|psychotria|momordica|luffa|cucurbita|mouse-ear cress|"
        r"cyclotide|thionin|plant defensin)\b",
        meta,
    ):
        return "Plant"
    if re.search(
        r"\b(?:rana|hyla|litoria|xenopus|phyllomedusa|bombina|odorrana|amolops|pelophylax|"
        r"hylarana|kassina|physalaemus|bufo|agalychnis|hymenochirus|hypsiboas|leptodactylus|"
        r"lithobates|glandirana|pachymedusa|fejevarya|limnonectes|alytes|kassinatuerin|"
        r"frog|frogs|toad|toads|amphibian|amphibians|salamander|newt|anura)\b",
        meta,
    ):
        return "Amphibian"
    if re.search(
        r"\b(?:drosophila|apis|bombyx|tenebrio|anopheles|aedes|culex|galleria|buthus|"
        r"mesobuthus|pandinus|tityus|androctonus|centruroides|lycosa|cupiennius|lachesana|"
        r"oxyopes|heterometrus|vespa|polistes|solenopsis|formica|myrmecia|dinoponera|"
        r"pachycondyla|penaeus|tachypleus|limulus|carcinus|hyalophora|manduca|spodoptera|"
        r"helicoverpa|locusta|acromyrmex|ixodes|ornithodoros|scolopendra|"
        r"scorpion|spider|bee|wasp|ant|beetle|mosquito|moth|insect|insects|arthropod|arthropods|crab|shrimp|tick|ticks|centipede)\b",
        meta,
    ):
        return "Arthropod_Insect"
    if re.search(
        r"\b(?:homo sapiens|mus musculus|rattus|bos taurus|sus scrofa|ovis aries|equus|capra|"
        r"oryctolagus|macaca|gallus|oncorhynchus|salmo|morone|pleuronectes|epinephelus|danio|"
        r"bungarus|naja|crotalus|bothrops|canis|felis|pan troglodytes|papio|cavia|mesocricetus|"
        r"human|bovine|porcine|murine|ovine|caprine|rabbit|mouse|rat|pig|sheep|goat|horse|"
        r"chicken|avian|fish|salmon|trout|snake|turtle|reptile|reptiles|mammal|mammals|vertebrate)\b",
        meta,
    ):
        return "Mammal_Vertebrate"
    if re.search(
        r"\b(?:bacillus|lactococcus|lactobacillus|enterococcus|staphylococcus|streptococcus|"
        r"streptomyces|pseudomonas|escherichia|pediococcus|carnobacterium|leuconostoc|"
        r"listeria|paenibacillus|clostridium|aspergillus|penicillium|pseudoplectania|eurotium|"
        r"fusarium|trichoderma|saccharomyces|bacteria|bacterial|bacterium|fungus|fungi|yeast|"
        r"archaea|cyanobacteria|halobacterium|actinomycete)\b",
        src,
    ):
        return "Microbial"
    if re.search(
        r"\b(?:plant|plants|seed|seeds|flower|cress|wheat|maize|rice|barley|tomato|tobacco|radish|spinach)\b",
        meta,
    ):
        return "Plant"
    if re.search(r"\b(?:protein derived|recombinant)\b", src):
        return "Synthetic"
    return "Other_Natural_or_Unknown"


# ---------------------------------------------------------------------------
# Target organism canonicalizer & kingdom/group classifier (taxonomy classification)
# ---------------------------------------------------------------------------

TARGET_RULES: list[tuple[str, str, str]] = [
    # --- True Plant-Pathogenic Filamentous Fungi ---
    (r"\bfusarium\s+oxyspor\w*|\bf\.\s*oxyspor\w*", "Fusarium oxysporum", "Fungi_Filamentous_Plant"),
    (r"\bfusarium\s+graminearum|\bf\.\s*graminearum", "Fusarium graminearum", "Fungi_Filamentous_Plant"),
    (r"\bfusarium\s+culmorum|\bf\.\s*culmorum", "Fusarium culmorum", "Fungi_Filamentous_Plant"),
    (r"\bfusarium\s+solani|\bf\.\s*solani", "Fusarium solani", "Fungi_Filamentous_Plant"),
    (r"\bfusarium\s+verticillioides|\bfusarium\s+moniliforme|\bf\.\s*(?:verticillioides|moniliforme)", "Fusarium verticillioides", "Fungi_Filamentous_Plant"),
    (r"\bfusarium\s+\w+", "Fusarium spp.", "Fungi_Filamentous_Plant"),
    (r"\bbotrytis\s+cinerea|\bb\.\s*cinerea", "Botrytis cinerea", "Fungi_Filamentous_Plant"),
    (r"\balternaria\s+brassici?cola|\ba\.\s*brassici?cola", "Alternaria brassicicola", "Fungi_Filamentous_Plant"),
    (r"\balternaria\s+\w+", "Alternaria spp.", "Fungi_Filamentous_Plant"),
    (r"\b(?:pyricularia|magnaporthe)\s+(?:oryzae|grisea)|\bm\.\s*(?:oryzae|grisea)", "Magnaporthe oryzae", "Fungi_Filamentous_Plant"),
    (r"\bverticillium\s+\w+|\bv\.\s*dahliae", "Verticillium spp.", "Fungi_Filamentous_Plant"),
    (r"\bcolletotrichum\s+\w+|\bc\.\s*(?:lindemuthianum|gloeosporioides)", "Colletotrichum spp.", "Fungi_Filamentous_Plant"),
    (r"\brhizoctonia\s+solani|\br\.\s*solani", "Rhizoctonia solani", "Fungi_Filamentous_Plant"),
    (r"\bsclerotinia\s+\w+", "Sclerotinia spp.", "Fungi_Filamentous_Plant"),
    (r"\bpenicillium\s+(?:digitatum|expansum|italicum|chrysogenum|\w+)|\bp\.\s*(?:digitatum|expansum|chrysogenum)", "Penicillium spp.", "Fungi_Filamentous_Plant"),
    (r"\bseptoria\s+\w+|\bzymoseptoria\s+\w+|\bcercospora\s+\w+|\bplectosphaerella\s+\w+|\bleptosphaeria\s+\w+|\bcladosporium\s+\w+|\bcurvularia\s+\w+|\bustilago\s+\w+|\bmonilinia\s+\w+", "Other_Plant_Fungi", "Fungi_Filamentous_Plant"),
    # --- Saprophytic / Model Filamentous Fungi (separated from plant pathogens) ---
    (r"\bneurospora\s+crassa|\bn\.\s*crassa", "Neurospora crassa", "Fungi_Filamentous_Model_Saprophyte"),
    # --- Oomycetes (Stramenopiles; separated from true Fungi kingdom) ---
    (r"\bphytophthora\s+\w+|\bp\.\s*(?:infestans|cactorum|parasitica|capsici)", "Phytophthora spp.", "Oomycete_Plant_Pathogen"),
    (r"\bpythium\s+\w+", "Pythium spp.", "Oomycete_Plant_Pathogen"),
    # --- Opportunistic / Clinical & Environmental Molds (Aspergillus & dermatophytes) ---
    (r"\baspergillus\s+fumigatus|\ba\.\s*fumigatus", "Aspergillus fumigatus", "Fungi_Filamentous_Opportunistic"),
    (r"\baspergillus\s+niger|\ba\.\s*niger", "Aspergillus niger", "Fungi_Filamentous_Opportunistic"),
    (r"\baspergillus\s+flavus|\ba\.\s*flavus", "Aspergillus flavus", "Fungi_Filamentous_Opportunistic"),
    (r"\baspergillus\s+\w+", "Aspergillus spp.", "Fungi_Filamentous_Opportunistic"),
    (r"\btrichophyton\s+\w+|\bmicrosporum\s+\w+|\bepidermophyton\s+\w+|\bmucor\s+\w+|\brhizopus\s+\w+", "Dermatophyte_or_Mold", "Fungi_Filamentous_Opportunistic"),
    # --- Yeasts ---
    (r"\bcandida\s+albicans|\bc\.\s*albicans", "Candida albicans", "Fungi_Yeast"),
    (r"\bcandida\s+tropicalis|\bc\.\s*tropicalis", "Candida tropicalis", "Fungi_Yeast"),
    (r"\bcandida\s+parapsilosis|\bc\.\s*parapsilosis", "Candida parapsilosis", "Fungi_Yeast"),
    (r"\bcandida\s+glabrata|\bc\.\s*glabrata", "Candida glabrata", "Fungi_Yeast"),
    (r"\bcandida\s+krusei|\bc\.\s*krusei", "Candida krusei", "Fungi_Yeast"),
    (r"\bcandida\s+\w+", "Candida spp.", "Fungi_Yeast"),
    (r"\bcryptococcus\s+neoformans|\bc\.\s*neoformans|\bcryptococcus\s+\w+", "Cryptococcus neoformans", "Fungi_Yeast"),
    (r"\bsaccharomyces\s+cerevisiae|\bs\.\s*cerevisiae", "Saccharomyces cerevisiae", "Fungi_Yeast"),
    (r"\bpichia\s+pastoris|\bp\.\s*pastoris|\btrichosporon\s+\w+|\bt\.\s*beigell?ii|\bmalassezia\s+\w+|\bkluyveromyces\s+\w+|\brhodotorula\s+\w+|\bschizosaccharomyces\s+\w+", "Other_Yeast", "Fungi_Yeast"),
    # --- Gram-Negative Bacteria ---
    (r"\bescherichia\s+coli|\be\.\s*coli", "Escherichia coli", "Gram_Negative_Bacteria"),
    (r"\bpseudomonas\s+aeruginosa|\bp\.\s*aeruginosa|\bb\.\s*pyocyaneus", "Pseudomonas aeruginosa", "Gram_Negative_Bacteria"),
    (r"\bpseudomonas\s+syringae|\bp\.\s*syringae", "Pseudomonas syringae", "Gram_Negative_Bacteria"),
    (r"\bpseudomonas\s+(?:putida|fluorescens|corrugata|\w+)|\bp\.\s*(?:putida|fluorescens|corrugata)", "Pseudomonas spp.", "Gram_Negative_Bacteria"),
    (r"\bklebsiella\s+pneumoniae?|\bk\.\s*pneumoniae?", "Klebsiella pneumoniae", "Gram_Negative_Bacteria"),
    (r"\bklebsiella\s+oxytoca|\bk\.\s*oxytoca", "Klebsiella oxytoca", "Gram_Negative_Bacteria"),
    (r"\bacinetobacter\s+baumannii|\ba\.\s*baumannii", "Acinetobacter baumannii", "Gram_Negative_Bacteria"),
    (r"\bacinetobacter\s+calcoaceticus|\ba\.\s*calcoaceticus", "Acinetobacter calcoaceticus", "Gram_Negative_Bacteria"),
    (r"\bsalmonella\s+(?:enterica|typhimurium|enteritidis|typhi|pullorum|choleraesuis|\w+)|\bs\.\s*(?:typhimurium|enterica|enteritidis|typhi|pullorum)", "Salmonella enterica", "Gram_Negative_Bacteria"),
    (r"\benterobacter\s+(?:cloacae|aerogenes|\w+)|\be\.\s*(?:cloacae|aerogenes)", "Enterobacter spp.", "Gram_Negative_Bacteria"),
    (r"\bxanthomonas\s+\w+|\bx\.\s*(?:vesicatoria|axonopodis|oryzae|campestris)", "Xanthomonas spp.", "Gram_Negative_Bacteria"),
    (r"\berwinia\s+\w+|\be\.\s*amylovora|\bpectobacterium\s+\w+|\bp\.\s*carotovorum", "Erwinia_Pectobacterium", "Gram_Negative_Bacteria"),
    (r"\bproteus\s+(?:mirabilis|vulgaris|\w+)|\bp\.\s*(?:mirabilis|vulgaris)", "Proteus spp.", "Gram_Negative_Bacteria"),
    (r"\bserratia\s+marcescens|\bs\.\s*marcescens", "Serratia marcescens", "Gram_Negative_Bacteria"),
    (r"\bshigella\s+\w+|\bs\.\s*(?:dysenteriae|flexneri|sonnei)|\bb\.\s*dysenteriae", "Shigella spp.", "Gram_Negative_Bacteria"),
    (r"\bvibrio\s+\w+|\bv\.\s*(?:anguillarum|alginolyticus|parahaemolyticus|harveyi|cholerae)", "Vibrio spp.", "Gram_Negative_Bacteria"),
    (r"\baeromonas\s+\w+|\ba\.\s*(?:salmonicida|hydrophila)|\bstenotrophomonas\s+\w+|\bs\.\s*maltophilia|\bburkholderia\s+\w+|\bcronobacter\s+\w+|\bc\.\s*sakazakii|\bpasteurella\s+\w+|\bp\.\s*multocida|\bhelicobacter\s+\w+|\bcampylobacter\s+\w+|\bneisseria\s+\w+|\bhaemophilus\s+\w+|\bralstonia\s+\w+|\bagrobacterium\s+\w+", "Other_Gram_Negative", "Gram_Negative_Bacteria"),
    # --- Gram-Positive Bacteria ---
    (r"\bstaphylococcus\s+aureus|\bs\.\s*aureus|\bmrsa\b", "Staphylococcus aureus", "Gram_Positive_Bacteria"),
    (r"\bstaphylococcus\s+epidermidis|\bs\.\s*epidermidis", "Staphylococcus epidermidis", "Gram_Positive_Bacteria"),
    (r"\bstaphylococcus\s+(?:simulans|xylosus|saprophyticus|haemolyticus|carnosus|\w+)|\bs\.\s*(?:xylosus|saprophyticus|haemolyticus)", "Staphylococcus spp.", "Gram_Positive_Bacteria"),
    (r"\bbacillus\s+subtilis|\bb\.\s*subtilis", "Bacillus subtilis", "Gram_Positive_Bacteria"),
    (r"\bbacillus\s+(?:cereus|megaterium|anthracis|licheniformis|thuringiensis|pumilus|\w+)|\bb\.\s*(?:cereus|megaterium|anthracis|licheniformis|thuringiensis|pumilus)", "Bacillus spp.", "Gram_Positive_Bacteria"),
    (r"\benterococcus\s+(?:faecalis|faecium|\w+)|\be\.\s*(?:faecalis|faecium)|\bp\.\s*faecalis", "Enterococcus spp.", "Gram_Positive_Bacteria"),
    (r"\bmicrococcus\s+(?:luteus|lysodeikticus|\w+)|\bm\.\s*(?:luteus|lysodeikticus)", "Micrococcus luteus", "Gram_Positive_Bacteria"),
    (r"\blisteria\s+(?:monocytogenes|innocua|ivanovii|\w+)|\bl\.\s*(?:monocytogenes|innocua)", "Listeria spp.", "Gram_Positive_Bacteria"),
    (r"\bstreptococcus\s+(?:pyogenes|pneumoniae|mutans|agalactiae|uberis|sanguinis|mitis|gordonii|\w+)|\bs\.\s*(?:pyogenes|pneumoniae|mutans|agalactiae|uberis|sanguinis|mitis|gordonii)", "Streptococcus spp.", "Gram_Positive_Bacteria"),
    (r"\blactococcus\s+\w+|\bl\.\s*lactis|\bs\.\s*lactis|\blactobacillus\s+\w+|\bpediococcus\s+\w+", "Lactic_Acid_Bacteria", "Gram_Positive_Bacteria"),
    (r"\bclavibacter\s+\w+|\bc\.\s*michiganensis|\bcorynebacterium\s+\w+|\bc\.\s*(?:xerosis|glutamicum)|\bmycobacterium\s+\w+|\bm\.\s*(?:tuberculosis|smegmatis)|\bpropionibacterium\s+\w+|\bp\.\s*acnes|\bcutibacterium\s+\w+|\bnocardia\s+\w+|\bn\.\s*asteroides|\bclostridium\s+\w+", "Other_Gram_Positive", "Gram_Positive_Bacteria"),
]
COMPILED_TARGET_RULES = [(re.compile(pat, flags=re.IGNORECASE), sp, grp) for pat, sp, grp in TARGET_RULES]

NON_MICROBIAL_PAT = re.compile(
    r"\b(?:h\.\s*(?:lung|breast|cervical|colon|hepatocellular|histiocytic|leukemia|melanoma|prostate|skin|kidney|brain|ovarian|gastric)|"
    r"hela|hek293|mcf-?7|a549|hep ?g2|vero|jurkat|k562|hl-?60|pc-?3|u937|ht-?29|caco-?2|nih|3t3|cho|p388|b16|raw ?264|"
    r"hiv-?1|hcv|hsv-?1|sars-cov|influenza|dengue|ebola|zika|plasmodium|leishmania|trypanosoma|toxoplasma|giardia)\b",
    flags=re.IGNORECASE,
)


def classify_target_organism(text: str) -> tuple[str, str]:
    if not text or not isinstance(text, str):
        return ("Unknown", "Unknown")
    if NON_MICROBIAL_PAT.search(text):
        return ("Non_Microbial", "Non_Microbial")
    for rx, sp, grp in COMPILED_TARGET_RULES:
        if rx.search(text):
            return (sp, grp)
    return ("Other_Microbial", "Unknown")


def target_kingdom(grp: str) -> str:
    if grp in {"Gram_Negative_Bacteria", "Gram_Positive_Bacteria"}:
        return "Bacteria"
    if grp in {
        "Fungi_Yeast",
        "Fungi_Filamentous_Opportunistic",
        "Fungi_Filamentous_Plant",
        "Fungi_Filamentous_Model_Saprophyte",
    }:
        return "Fungi"
    if grp == "Oomycete_Plant_Pathogen":
        return "Oomycete"
    return "Other"


# ---------------------------------------------------------------------------
# Structured Bibliographic Year & Per-Assay [Ref.PMID] Parser
# ---------------------------------------------------------------------------

def parse_single_ref_year(ref_chunk: str) -> float:
    """Extract publication year from one bibliographic string WITHOUT matching page/article numbers.

    Strips DOIs, Epub dates, and `:pages` / `:article_id` segments before matching
    years so `Parasitol Res. 2019 Jun;118(6):1993-1998.` -> 2019 (NOT 1993) and
    `Cells. 2020 Aug 29;9(9):1989.` -> 2020 (NOT 1989).
    """
    if not ref_chunk or not isinstance(ref_chunk, str):
        return float("nan")
    s = ref_chunk.strip()
    if not s or s.lower() in {"not found", "not available", "unknown", "nan"}:
        return float("nan")
    # Remove DOI, Epub, eCollection, and colon-preceded page/article numbers
    s_clean = re.sub(r"\bdoi\s*:.*$", "", s, flags=re.IGNORECASE)
    s_clean = re.sub(r"\bEpub\b.*$", "", s_clean, flags=re.IGNORECASE)
    s_clean = re.sub(r"\beCollection\b.*$", "", s_clean, flags=re.IGNORECASE)
    # Remove :page-page or :article_number (e.g. ":1993-1998", ": 1989.", ":e0031124")
    s_clean = re.sub(r":\s*[A-Za-z]?\d+(?:\s*[-–]\s*[A-Za-z]?\d+)?", "", s_clean)
    # Preferred bibliographic year positions:
    # 1) "Journal. 2019 Jun;" or "Journal 2006;" or "(2019)" or ", 2020," or "2020."
    m_pref = re.search(
        r"(?:[\.\s,(;])(19[5-9]\d|20[0-2]\d)(?=\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|[;,\)\.\s]|$))",
        s_clean,
        flags=re.IGNORECASE,
    )
    if m_pref:
        yr = int(m_pref.group(1))
        if 1950 <= yr <= 2026:
            return float(yr)
    return float("nan")


def parse_dramp_reference_map(pmid_val: Any, ref_val: Any) -> dict[str, Any]:
    """Build per-record PMID -> publication year map and cutoff-spanning flags."""
    pmids_raw = [p.strip() for p in str(pmid_val or "").split("##") if p.strip()]
    refs_raw = [r.strip() for r in str(ref_val or "").split("##") if r.strip()]
    ref_years = [parse_single_ref_year(r) for r in refs_raw]
    valid_years = [int(y) for y in ref_years if math.isfinite(y)]

    pmid_to_year: dict[str, int] = {}
    if len(pmids_raw) == len(refs_raw) and len(pmids_raw) > 0:
        for p, y in zip(pmids_raw, ref_years):
            p_digits = re.sub(r"\D+", "", p)
            if p_digits and math.isfinite(y):
                pmid_to_year[p_digits] = int(y)
    elif len(pmids_raw) == 1 and len(valid_years) >= 1:
        p_digits = re.sub(r"\D+", "", pmids_raw[0])
        if p_digits:
            pmid_to_year[p_digits] = min(valid_years)

    min_y = float(min(valid_years)) if valid_years else float("nan")
    max_y = float(max(valid_years)) if valid_years else float("nan")
    spans_2018 = int(math.isfinite(min_y) and math.isfinite(max_y) and min_y <= 2018 and max_y >= 2019)
    return {
        "pmid_to_year": pmid_to_year,
        "min_pub_year": min_y,
        "max_pub_year": max_y,
        "n_refs": len(refs_raw),
        "pub_year_spans_2018": spans_2018,
    }


REF_TAG_RE = re.compile(r"\[Ref[\.:\s]*(\d{5,10})\]", flags=re.IGNORECASE)


# ---------------------------------------------------------------------------
# Quantitative DRAMP Target_Organism parser
# ---------------------------------------------------------------------------

UNIT_PAT = (
    r"μg\s*/\s*ml|µg\s*/\s*ml|ug\s*/\s*ml|mg\s*/\s*ml|ng\s*/\s*ml|"
    r"μg\s*ml[−-]1|µg\s*ml[−-]1|ug\s*ml[−-]1|"
    r"μmol\s*/\s*l|µmol\s*/\s*l|umol\s*/\s*l|mmol\s*/\s*l|nmol\s*/\s*l|"
    r"μm|µm|um|nm|mm|mg\s*/\s*l|μg\s*/\s*l|µg\s*/\s*l|ug\s*/\s*l|g\s*/\s*l"
)

QUANT_PAREN_RE = re.compile(
    r"(?P<metric>MIC\d*|MBC\d*|MFC\d*|MEC\d*|IC\d+|EC\d+|LC\d+|LD\d+)\s*"
    r"(?P<op>>=|<=|≥|≤|>|<|=|:|~|≈)\s*"
    r"(?P<v1>\d+(?:\.\d+)?)\s*(?:(?:-|–|to)\s*(?P<v2>\d+(?:\.\d+)?))?\s*"
    r"(?:±\s*\d+(?:\.\d+)?)?\s*"
    rf"(?P<unit>{UNIT_PAT})",
    flags=re.IGNORECASE,
)


def parse_dramp_target_assays(
    dramp_id: str,
    seq: str,
    mw_da: float,
    target_text: str,
    ref_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Parse organism-linked quantitative assays with full interval bounds and per-assay PMID dating."""
    if not isinstance(target_text, str) or not target_text.strip():
        return []
    target_text = target_text.translate(SUBSCRIPT_TRANS)
    pmid_map = ref_info["pmid_to_year"]
    min_y = ref_info["min_pub_year"]
    spans_2018 = ref_info["pub_year_spans_2018"]

    # Split major sections by ## first to preserve [Ref.PMID] scope across each section
    sections = target_text.split("##")
    active_pmid: str | None = None
    records: list[dict[str, Any]] = []

    for sec in sections:
        m_ref_sec = REF_TAG_RE.search(sec)
        if m_ref_sec:
            active_pmid = m_ref_sec.group(1)
        chunks = re.split(r"(?<=\))\s*[,;]\s*|\s*;\s*|\n+", sec)
        for ch in chunks:
            ch_s = ch.strip()
            if not ch_s:
                continue
            m_ref_ch = REF_TAG_RE.search(ch_s)
            if m_ref_ch:
                active_pmid = m_ref_ch.group(1)

            m_list = list(QUANT_PAREN_RE.finditer(ch_s))
            if not m_list:
                continue
            org_prefix = ch_s[: m_list[0].start()].strip(" ()[].,;:-")
            org_prefix = re.sub(r"\[Ref[^\]]*\]", "", org_prefix, flags=re.IGNORECASE).strip()
            org_prefix = re.sub(
                r"^(?:(?:Drug-susceptible|Drug-resistant)\s+)?(?:Gram-?(?:positive|negative)\s+bacteri\w*|Fungi|Yeast|Mold|Bacteria|PD)\s*:\s*",
                "",
                org_prefix,
                flags=re.IGNORECASE,
            ).strip()
            sp, grp = classify_target_organism(org_prefix)
            if grp not in {
                "Gram_Negative_Bacteria",
                "Gram_Positive_Bacteria",
                "Fungi_Yeast",
                "Fungi_Filamentous_Opportunistic",
                "Fungi_Filamentous_Plant",
                "Fungi_Filamentous_Model_Saprophyte",
                "Oomycete_Plant_Pathogen",
            }:
                continue

            # Resolve per-assay publication year
            assay_yr = float("nan")
            year_ambig = 0
            if active_pmid and active_pmid in pmid_map:
                assay_yr = float(pmid_map[active_pmid])
            elif spans_2018 == 1:
                assay_yr = float("nan")
                year_ambig = 1
            else:
                assay_yr = min_y

            for m in m_list:
                metric = m.group("metric").upper()
                op = m.group("op")
                v1 = float(m.group("v1"))
                v2_s = m.group("v2")
                is_range = 1 if v2_s else 0
                is_approx = 1 if op in {"~", "≈"} else 0
                v_lo_raw = min(v1, float(v2_s)) if v2_s else v1
                v_hi_raw = max(v1, float(v2_s)) if v2_s else v1
                val_raw = math.sqrt(v_lo_raw * v_hi_raw) if (is_range and v_lo_raw > 0 and v_hi_raw > 0) else v1
                unit_raw = re.sub(r"\s+", "", m.group("unit"))
                val_uM, ufam = convert_conc_to_uM(val_raw, unit_raw, mw_da)
                lo_uM, _ = convert_conc_to_uM(v_lo_raw, unit_raw, mw_da)
                hi_uM, _ = convert_conc_to_uM(v_hi_raw, unit_raw, mw_da)
                if not (math.isfinite(val_uM) and 0 < val_uM <= 1e6 and math.isfinite(lo_uM) and math.isfinite(hi_uM)):
                    continue
                is_rc = 1 if op in {">", ">=", "≥"} else 0
                is_rc_strict = 1 if op == ">" else 0
                is_lc = 1 if op in {"<", "<=", "≤"} else 0
                is_exact_pt = 1 if (is_rc == 0 and is_lc == 0 and is_range == 0 and is_approx == 0) else 0
                def16 = classify_interval_threshold(lo_uM, hi_uM, is_lc, is_rc, 16.0, is_approx, right_strict=is_rc_strict)
                def32 = classify_interval_threshold(lo_uM, hi_uM, is_lc, is_rc, 32.0, is_approx, right_strict=is_rc_strict)
                records.append({
                    "dramp_id": dramp_id,
                    "sequence": seq,
                    "organism_raw": org_prefix[:120],
                    "target_species": sp,
                    "target_group": grp,
                    "target_kingdom": target_kingdom(grp),
                    "metric_type": metric,
                    "is_mic_metric": 1 if metric.startswith("MIC") else 0,
                    "operator": op,
                    "value_raw": round(val_raw, 6),
                    "unit_raw": unit_raw,
                    "unit_family": ufam,
                    "value_uM": round(val_uM, 6),
                    "val_low_uM": round(lo_uM, 6),
                    "val_high_uM": round(hi_uM, 6),
                    "log10_value_uM": round(math.log10(val_uM), 6),
                    "is_right_censored": is_rc,
                    "is_left_censored": is_lc,
                    "is_range": is_range,
                    "is_approx": is_approx,
                    "is_exact_uncensored": is_exact_pt,
                    "definite_active_16uM": def16,
                    "definite_active_32uM": def32,
                    "assay_pmid": active_pmid or "",
                    "assay_pub_year": assay_yr,
                    "assay_year_ambiguous_2018": year_ambig,
                })
    return records


# ---------------------------------------------------------------------------
# Strict Endpoint-Separated Hemolysis & Cytotoxicity Parsers
# ---------------------------------------------------------------------------

# Anchored strictly to NO-INFORMATION sentinels (stripped of leading [Ref.XXXX] tags)
NO_HEM_INFO_RE = re.compile(
    r"^\s*(?:no hemolysis information.*|no hemolytic (?:activity\s+)?(?:information|data).*|"
    r"no hemolysis data.*|not found(?:\s+in\s+the\s+literature)?\.?|not included(?:\s+yet)?\.?|not available\.?|"
    r"unknown\.?|no data(?:\s+found)?\.?|none\.?|n/?a\.?|nd\.?|nan|\s*)$",
    flags=re.IGNORECASE,
)
NO_CYT_INFO_RE = re.compile(
    r"^\s*(?:no cytotoxicity information.*|no cytotoxic (?:activity\s+)?(?:information|data).*|"
    r"no cytotoxicity data.*|not found(?:\s+in\s+the\s+literature)?\.?|not included(?:\s+yet)?\.?|not available\.?|"
    r"unknown\.?|no data(?:\s+found)?\.?|none\.?|n/?a\.?|nd\.?|nan|\s*)$",
    flags=re.IGNORECASE,
)
SUBSCRIPT_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def _strip_ref_prefixes(s: str) -> str:
    return re.sub(r"^(?:\s*\[Ref[^\]]*\]\s*)+", "", s, flags=re.IGNORECASE).strip()
HAS_CONC_OR_METRIC_RE = re.compile(
    rf"(?:HC\d+|HD\d+|EC\d+|IC\d+|LC\d+|LD\d+|CC\d+|MHC|%|\d+\s*(?:{UNIT_PAT}))",
    flags=re.IGNORECASE,
)

# Explicit named endpoints (HC50 class vs MHC/HC10 secondary class)
NAMED_TOX_RE = re.compile(
    r"(?P<metric>HC50|HD50|HL50|EC50|IC50|LC50|LD50|CC50|MHC|HC25|HC20|HC10|HD10|HC5|HD5)\s*"
    r"(?P<op>>=|<=|≥|≤|>|<|=|:|~|≈)\s*"
    r"(?P<v1>\d+(?:\.\d+)?)\s*(?:(?:-|–|to)\s*(?P<v2>\d+(?:\.\d+)?))?\s*"
    r"(?:±\s*\d+(?:\.\d+)?)?\s*"
    rf"(?P<unit>{UNIT_PAT})",
    flags=re.IGNORECASE,
)

# Paired list: e.g. "2.9% and 75% hemolysis at concentrations of 12.5 uM and 100 uM" (preserves leading comparators)
PAIRED_PCT_LIST_RE = re.compile(
    r"(?P<pop1>>=|<=|≥|≤|>|<|~|≈)?\s*(?P<p1>\d+(?:\.\d+)?)\s*%\s*(?:and|,)\s*"
    r"(?P<pop2>>=|<=|≥|≤|>|<|~|≈)?\s*(?P<p2>\d+(?:\.\d+)?)\s*%\s*hemoly\w*[^0-9]{0,40}?"
    rf"(?P<c1>\d+(?:\.\d+)?)\s*(?P<u1>{UNIT_PAT})?\s*(?:and|,)\s*(?P<c2>\d+(?:\.\d+)?)\s*(?P<u2>{UNIT_PAT})",
    flags=re.IGNORECASE,
)

# Single percentage-at-concentration with BOTH percentage and concentration operators preserved
PCT_HEM_RE1 = re.compile(
    r"(?P<pop>>=|<=|≥|≤|>|<|~|≈)?\s*(?P<pct>\d+(?:\.\d+)?)\s*%\s*"
    r"(?:hemoly\w*|lysis|erythroc\w*|rbc|hRBC)?[^0-9<>≤≥]{0,45}?"
    r"(?P<cop>>=|<=|≥|≤|>|<|=|:|~|≈|\bat\b|\bof\b|\bup\s+tp\b|\bup\s+to\b)\s*"
    r"(?:the\s+peptide\s+concentration\s+of\s+|concentrations?\s+of\s+|a\s+concentration\s+of\s+)?"
    r"(?P<c1>\d+(?:\.\d+)?)\s*(?:(?:-|–|to)\s*(?P<c2>\d+(?:\.\d+)?))?\s*"
    rf"(?P<unit>{UNIT_PAT})",
    flags=re.IGNORECASE,
)
PCT_HEM_RE2 = re.compile(
    r"(?P<cop>up\s+to|up\s+tp|at|below|>=|<=|≥|≤|>|<)\s*"
    r"(?:the\s+peptide\s+concentration\s+of\s+|concentrations?\s+of\s+|a\s+concentration\s+of\s+)?"
    r"(?P<c1>\d+(?:\.\d+)?)\s*(?:(?:-|–|to)\s*(?P<c2>\d+(?:\.\d+)?))?\s*"
    rf"(?P<unit>{UNIT_PAT})[^0-9<>≤≥]{{0,55}}?"
    r"(?P<pop>>=|<=|≥|≤|>|<|~|≈)?\s*(?P<pct>\d+(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)

# Explicit observed negative with dose bound (includes "up tp" typo, British "haemolytic", "not active", & "ranging from X to Y")
NO_HEM_DOSE_RE = re.compile(
    r"(?:no\s+ha?emolysis|no\s+ha?emolytic\s+activity|not\s+ha?emolytic|non-?ha?emolytic|not\s+active|"
    r"no\s+significant\s+ha?emolysis|negligible\s+ha?emolysis|did\s+not\s+(?:cause|show|induce)\s+ha?emolysis)"
    r"[^0-9]{0,65}?(?:(?P<cop>up\s+to|up\s+tp|at|below|<=|≤|ranging\s+from\s+\d+(?:\.\d+)?\s*(?:" + UNIT_PAT + r")?\s*(?:to|-|–))\s*)?"
    r"(?P<c1>\d+(?:\.\d+)?)\s*(?:(?:-|–|to)\s*(?P<c2>\d+(?:\.\d+)?))?\s*"
    rf"(?P<unit>{UNIT_PAT})",
    flags=re.IGNORECASE,
)
NO_HEM_DOSE_REV_RE = re.compile(
    r"(?P<cop>up\s*to|up\s*tp|at|below)\s*(?P<c1>\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>{UNIT_PAT})[^a-z]{{0,20}}(?:no\s+hemolysis|no\s+hemolytic|not\s+hemolytic|non-?hemolytic)",
    flags=re.IGNORECASE,
)
NO_CYT_DOSE_RE = re.compile(
    r"(?:no\s+cytotoxicity|no\s+cytotoxic\s+activity|not\s+cytotoxic|non-?cytotoxic|"
    r"no\s+significant\s+cytotox\w*|did\s+not\s+observe\s+any\s+decrease\s+in\s+live\s+cells)"
    r"[^0-9]{0,75}?(?:(?:up\s+to|up\s+tp|at|as\s+high\s+as|highest\s+concentrations?\s+tested\s*\(|ranging\s+from\s+\d+(?:\.\d+)?\s*(?:" + UNIT_PAT + r")?\s*(?:to|-|–))\s*)?"
    r"(?P<c1>\d+(?:\.\d+)?)\s*(?:(?:-|–|to)\s*(?P<c2>\d+(?:\.\d+)?))?\s*"
    rf"(?P<unit>{UNIT_PAT})",
    flags=re.IGNORECASE,
)
NO_CYT_DOSE_REV_RE = re.compile(
    r"(?:up\s*to|up\s*tp|at)\s*(?P<c1>\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>{UNIT_PAT})[^a-z]{{0,25}}(?:no\s+cytotoxicity|not\s+cytotoxic|non-?cytotoxic)",
    flags=re.IGNORECASE,
)


def detect_rbc_species(raw: str) -> str:
    low = str(raw or "").lower()
    if any(k in low for k in ["human", "hrbc", "h-rbc"]):
        return "Human"
    if any(k in low for k in ["mouse", "mice", "murine", "rat", "mrbc"]):
        return "Rodent"
    if any(k in low for k in ["sheep", "bovine", "calf", "cow", "ovine", "srbc"]):
        return "Ruminant"
    if "rabbit" in low:
        return "Rabbit"
    if any(k in low for k in ["pig", "porcine", "swine"]):
        return "Porcine"
    if any(k in low for k in ["chicken", "horse", "equine", "dog", "canine", "fish"]):
        return "Other_Vertebrate"
    return "Unspecified"


def _strip_control_prefix(clause: str) -> str:
    """In comparative control sentences (e.g. 'melittin revealed 100% ... but Hn-Mc was 1.1%'),
    isolate the target peptide's clause after 'but'/'whereas'/'while' while preserving concentration if referenced."""
    low = clause.lower()
    if any(k in low for k in ["melittin", "triton", "positive control"]) and any(
        sep in low for sep in [" but ", " whereas ", " while "]
    ):
        # Capture reference concentration before 'but' in case target says "at the same concentration"
        m_c = re.search(rf"(\d+(?:\.\d+)?\s*(?:{UNIT_PAT}))", clause, flags=re.IGNORECASE)
        ref_conc = m_c.group(1) if m_c else ""
        parts = re.split(r"\b(?:but|whereas|while)\b", clause, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            tail = parts[1].strip()
            if ref_conc and "same concentration" in tail.lower():
                tail = re.sub(r"the\s+same\s+concentration", ref_conc, tail, flags=re.IGNORECASE)
            return tail
    return clause


def parse_hemolysis_entry(
    text: str,
    mw_da: float,
    ref_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict endpoint-separated hemolysis parser.

    Primary binary label `hem_binary_hc50_50uM` is set ONLY when mathematically
    determined for the stated threshold HC50 <= 50 uM by either:
      (a) Strict HC50/HD50/EC50/HL50/IC50/LC50/LD50 or exact 50% hemolysis with interval bounds,
      (b) Monotonic lysis observation proving >=50% lysis at <=50 uM (1.0) or <50% lysis at >=50 uM (0.0),
      (c) Observed "no hemolysis up to C" with C >= 50 uM (0.0), or
      (d) MHC/HC10/HC5 > 50 uM (0.0 by monotonicity; MHC/HC10 <= 50 uM remains NaN).
    Qualitative dose-free statements remain NaN for `hem_binary_hc50_50uM`
    """
    raw = str(text or "").strip().translate(SUBSCRIPT_TRANS)
    rbc_sp = detect_rbc_species(raw)

    def _empty(state: str, tested: int = 0) -> dict[str, Any]:
        return {
            "hem_tested": tested,
            "hem_state": state,
            "hem_metric": "",
            "hem_rbc_species": rbc_sp,
            "hem_strict_hc50_uM": float("nan"),
            "hem_strict_hc50_low_uM": float("nan"),
            "hem_strict_hc50_high_uM": float("nan"),
            "hem_strict_hc50_right_censored": 0,
            "hem_strict_hc50_left_censored": 0,
            "hem_strict_hc50_is_range": 0,
            "hem_strict_hc50_is_approx": 0,
            "hem_strict_hc50_is_exact_point": 0,
            "hem_mhc_hc10_uM": float("nan"),
            "hem_mhc_hc10_right_censored": 0,
            "hem_nonhem_bound_uM": float("nan"),
            "hem_pct_val": float("nan"),
            "hem_pct_conc_uM": float("nan"),
            "hem_binary_hc50_50uM": float("nan"),
            "hem_binary_source": "",
            "hem_endpoint_conflict": 0,
            "hem_qual_label": "",
            "hem_pub_year": float("nan"),
            "hem_year_ambiguous_2018": 0,
        }

    raw_no_ref = _strip_ref_prefixes(raw)
    if not raw_no_ref or (NO_HEM_INFO_RE.match(raw_no_ref) and not HAS_CONC_OR_METRIC_RE.search(raw_no_ref)):
        return _empty("Untested_or_Unrecorded", tested=0)

    # Resolve hemolysis publication year if ref_info given
    hem_pub_yr = float("nan")
    hem_yr_ambig = 0
    if ref_info is not None:
        m_ref = REF_TAG_RE.search(raw)
        if m_ref and m_ref.group(1) in ref_info["pmid_to_year"]:
            hem_pub_yr = float(ref_info["pmid_to_year"][m_ref.group(1)])
        elif ref_info["pub_year_spans_2018"] == 1:
            hem_pub_yr = float("nan")
            hem_yr_ambig = 1
        else:
            hem_pub_yr = ref_info["min_pub_year"]

    # Split into sub-clauses cleanly (keep decimal numbers intact)
    raw_clauses = [
        _strip_control_prefix(c.strip())
        for c in re.split(r"##|;|\n|(?<=[^0-9])\.\s+(?=[A-Z\[])", raw)
        if c.strip()
    ]

    strict_hc50_obs: list[dict[str, Any]] = []
    mhc_obs: list[dict[str, Any]] = []
    pct_obs: list[dict[str, Any]] = []
    nonhem_bounds: list[tuple[float, bool]] = []  # (conc_uM, is_strict_below)

    for cl in raw_clauses:
        cl_pct_start = len(pct_obs)
        # 1. Explicit named endpoints (HC50/HD50/EC50/IC50/LC50/LD50 vs MHC/HC10/HC5/HC20)
        for m in NAMED_TOX_RE.finditer(cl):
            met = m.group("metric").upper()
            op = m.group("op")
            v1 = float(m.group("v1"))
            v2_s = m.group("v2")
            is_rng = 1 if v2_s else 0
            is_app = 1 if op in {"~", "≈"} else 0
            v_lo = min(v1, float(v2_s)) if v2_s else v1
            v_hi = max(v1, float(v2_s)) if v2_s else v1
            val = math.sqrt(v_lo * v_hi) if (is_rng and v_lo > 0 and v_hi > 0) else v1
            u_raw = re.sub(r"\s+", "", m.group("unit"))
            uM, _ = convert_conc_to_uM(val, u_raw, mw_da)
            lo_uM, _ = convert_conc_to_uM(v_lo, u_raw, mw_da)
            hi_uM, _ = convert_conc_to_uM(v_hi, u_raw, mw_da)
            if not (math.isfinite(uM) and 0 < uM <= 1e6):
                continue
            rc = 1 if op in {">", ">=", "≥"} else 0
            rc_strict = 1 if op == ">" else 0
            lc = 1 if op in {"<", "<=", "≤"} else 0
            if met in {"HC50", "HD50", "HL50", "EC50", "IC50", "LC50", "LD50"}:
                strict_hc50_obs.append({
                    "metric": met, "uM": uM, "lo": lo_uM, "hi": hi_uM,
                    "rc": rc, "lc": lc, "is_rng": is_rng, "is_app": is_app,
                    "bin": classify_interval_threshold(lo_uM, hi_uM, lc, rc, 50.0, is_app, right_strict=rc_strict),
                })
            else:
                # MHC / HC10 / HC5 / HC20 / HC25: ONLY MHC/HC10 > 50 uM proves HC50 > 50 uM
                mhc_bin = (
                    0.0
                    if (lo_uM > 50.0 and lc == 0 and is_app == 0)
                    or (rc == 1 and ((lo_uM >= 50.0 and rc_strict == 1) or lo_uM > 50.0))
                    else float("nan")
                )
                mhc_obs.append({"metric": met, "uM": uM, "rc": rc, "lc": lc, "bin": mhc_bin})

        # 2. Paired percentage-concentration lists
        cl_for_single_pct = cl
        for mp in PAIRED_PCT_LIST_RE.finditer(cl):
            u2 = re.sub(r"\s+", "", mp.group("u2"))
            u1 = re.sub(r"\s+", "", mp.group("u1")) if mp.group("u1") else u2
            pop1 = (mp.group("pop1") or "=").strip()
            pop2 = (mp.group("pop2") or "=").strip()
            for pop_s, p_s, c_s, u_s in [
                (pop1, mp.group("p1"), mp.group("c1"), u1),
                (pop2, mp.group("p2"), mp.group("c2"), u2),
            ]:
                pct_v = float(p_s)
                c_uM, _ = convert_conc_to_uM(float(c_s), u_s, mw_da)
                if math.isfinite(c_uM) and 0 < c_uM <= 1e6 and 0 <= pct_v <= 105:
                    pct_obs.append({"pop": pop_s, "pct": pct_v, "cop": "=", "lo": c_uM, "hi": c_uM, "uM": c_uM, "is_rng": 0})
            cl_for_single_pct = cl_for_single_pct[: mp.start()] + " " + cl_for_single_pct[mp.end() :]

        # 3. Single percentage-at-concentration clauses (split further on comma to avoid cross-pairing)
        for sub_cl in re.split(r",", cl_for_single_pct):
            sub_cl = sub_cl.strip()
            if not sub_cl or "%" not in sub_cl:
                continue
            matched_here = False
            for rx in (PCT_HEM_RE1, PCT_HEM_RE2):
                for m in rx.finditer(sub_cl):
                    pct_v = float(m.group("pct"))
                    pop = (m.group("pop") or "=").strip()
                    cop = (m.group("cop") or "=").strip().lower()
                    c1 = float(m.group("c1"))
                    c2_s = m.group("c2")
                    is_rng = 1 if c2_s else 0
                    v_lo = min(c1, float(c2_s)) if c2_s else c1
                    v_hi = max(c1, float(c2_s)) if c2_s else c1
                    val = math.sqrt(v_lo * v_hi) if (is_rng and v_lo > 0 and v_hi > 0) else c1
                    u_s = re.sub(r"\s+", "", m.group("unit"))
                    c_uM, _ = convert_conc_to_uM(val, u_s, mw_da)
                    lo_uM, _ = convert_conc_to_uM(v_lo, u_s, mw_da)
                    hi_uM, _ = convert_conc_to_uM(v_hi, u_s, mw_da)
                    if not (math.isfinite(c_uM) and 0 < c_uM <= 1e6 and 0 <= pct_v <= 105):
                        continue
                    matched_here = True
                    # Exact 50% hemolysis statement (e.g. "50% Hemolysis > 64 uM", "50% hemolysis at 100 uM") -> Strict_HC50
                    if abs(pct_v - 50.0) < 1e-6 and pop in {"=", ""}:
                        rc = 1 if cop in {">", ">=", "≥"} else 0
                        rc_strict = 1 if cop == ">" else 0
                        lc = 1 if cop in {"<", "<=", "≤"} else 0
                        is_app = 1 if cop in {"~", "≈"} else 0
                        strict_hc50_obs.append({
                            "metric": "HC50_PCT50", "uM": c_uM, "lo": lo_uM, "hi": hi_uM,
                            "rc": rc, "lc": lc, "is_rng": is_rng, "is_app": is_app,
                            "bin": classify_interval_threshold(lo_uM, hi_uM, lc, rc, 50.0, is_app, right_strict=rc_strict),
                        })
                    else:
                        pct_obs.append({
                            "pop": pop, "pct": pct_v, "cop": cop,
                            "lo": lo_uM, "hi": hi_uM, "uM": c_uM, "is_rng": is_rng,
                        })
                if matched_here:
                    break

        # 4. Explicit observed "no hemolysis up to C" lower bounds
        # Guard against promoting qualitative parenthetical tags after quantitative positive % lysis
        # (e.g. Hemolytik1046: "60.8% hemolysis at 100uM (non-hemolytic)") into negative dose bounds
        # Keep genuine "~0% hemolysis at 200uM (non-hemolytic)" records intact (pct == 0.0).
        cl_pct_obs = pct_obs[cl_pct_start:]
        cl_has_pos_pct = any(p["pct"] > 0.0 for p in cl_pct_obs)
        cl_has_high_pct = any(p["pct"] >= 50.0 for p in cl_pct_obs)
        rx_nh_list = []
        if not cl_has_high_pct:
            rx_nh_list.append(NO_HEM_DOSE_RE)
        if not cl_has_pos_pct:
            rx_nh_list.append(NO_HEM_DOSE_REV_RE)
        for rx_nh in rx_nh_list:
            for m_nh in rx_nh.finditer(cl):
                c1 = float(m_nh.group("c1"))
                c2_s = m_nh.groupdict().get("c2")
                c_max = max(c1, float(c2_s)) if c2_s else c1
                u_s = re.sub(r"\s+", "", m_nh.group("unit"))
                c_uM, _ = convert_conc_to_uM(c_max, u_s, mw_da)
                cop_nh = (m_nh.groupdict().get("cop") or "").strip().lower()
                is_strict_below = cop_nh == "below"
                if math.isfinite(c_uM) and 0 < c_uM <= 1e6:
                    nonhem_bounds.append((c_uM, is_strict_below))

    # Evaluate strict monotonic binary outcome for each percentage observation
    pct_bins: list[float] = []
    for po in pct_obs:
        pop, pct_v, cop, lo_uM, hi_uM = po["pop"], po["pct"], po["cop"], po["lo"], po["hi"]
        is_conc_le = cop in {"=", ":", "at", "of", "<", "<=", "≤"}
        is_conc_ge = cop in {"=", ":", "at", "of", ">", ">=", "≥", "up to", "up tp"}
        is_pct_ge = pop in {"=", ">", ">=", "≥"}
        is_pct_le = pop in {"=", "<", "<=", "≤"}
        b_val = float("nan")
        # Proves HC50 <= 50 uM ONLY if >=50% hemolysis at <=50 uM
        if pct_v >= 50.0 and is_pct_ge and hi_uM <= 50.0 and is_conc_le:
            b_val = 1.0
        # Proves HC50 > 50 uM ONLY if <50% hemolysis at >=50 uM (or <=50% with strict < at >=50 uM)
        elif ((pct_v < 50.0 and is_pct_le) or (pct_v <= 50.0 and pop == "<")) and lo_uM >= 50.0 and is_conc_ge:
            b_val = 0.0
        # Also if >50% hemolysis with conc > 50 uM (e.g., "68% at 100 uM"): HC50 < 100, INDETERMINATE vs 50
        # If <50% hemolysis with conc < 50 uM (e.g., "<20% at 40 uM"): HC50 > 40, INDETERMINATE vs 50
        po["bin"] = b_val
        if math.isfinite(b_val):
            pct_bins.append(b_val)

    # Assemble primary result with strict endpoint precedence and conflict audit
    res = _empty("Tested_Qualitative_NoDose", tested=1)
    res["hem_pub_year"] = hem_pub_yr
    res["hem_year_ambiguous_2018"] = hem_yr_ambig

    if strict_hc50_obs:
        strict_hc50_obs.sort(key=lambda d: d["uM"])
        # Prefer exact uncensored points for representative quantitative HC50 when present
        exact_only = [d for d in strict_hc50_obs if d["rc"] == 0 and d["lc"] == 0 and d["is_rng"] == 0 and d["is_app"] == 0]
        pick_pool = exact_only if exact_only else strict_hc50_obs
        rep = pick_pool[len(pick_pool) // 2]
        res["hem_state"] = "Tested_Strict_HC50"
        res["hem_metric"] = rep["metric"]
        res["hem_strict_hc50_uM"] = round(rep["uM"], 6)
        res["hem_strict_hc50_low_uM"] = round(rep["lo"], 6)
        res["hem_strict_hc50_high_uM"] = round(rep["hi"], 6)
        res["hem_strict_hc50_right_censored"] = rep["rc"]
        res["hem_strict_hc50_left_censored"] = rep["lc"]
        res["hem_strict_hc50_is_range"] = rep["is_rng"]
        res["hem_strict_hc50_is_approx"] = rep["is_app"]
        res["hem_strict_hc50_is_exact_point"] = 1 if (rep["rc"] == 0 and rep["lc"] == 0 and rep["is_rng"] == 0 and rep["is_app"] == 0) else 0
    if mhc_obs:
        mhc_obs.sort(key=lambda d: d["uM"])
        rep_m = mhc_obs[len(mhc_obs) // 2]
        res["hem_mhc_hc10_uM"] = round(rep_m["uM"], 6)
        res["hem_mhc_hc10_right_censored"] = rep_m["rc"]
        if res["hem_state"] == "Tested_Qualitative_NoDose":
            res["hem_state"] = "Tested_MHC_HC10_Secondary"
            res["hem_metric"] = rep_m["metric"]
    if pct_obs:
        # Store highest-concentration or decisive pct observation for audit transparency
        dec_pct = [p for p in pct_obs if math.isfinite(p["bin"])]
        rep_p = dec_pct[0] if dec_pct else pct_obs[0]
        res["hem_pct_val"] = round(rep_p["pct"], 3)
        res["hem_pct_conc_uM"] = round(rep_p["uM"], 6)
        if res["hem_state"] == "Tested_Qualitative_NoDose":
            res["hem_state"] = "Tested_Monotonic_Pct"
            res["hem_metric"] = "PCT_AT_CONC"
    if nonhem_bounds:
        max_nh = max(c for c, _ in nonhem_bounds)
        res["hem_nonhem_bound_uM"] = round(max_nh, 6)
        if res["hem_state"] == "Tested_Qualitative_NoDose":
            res["hem_state"] = "Tested_NoHem_Dose_Bound"
            res["hem_metric"] = "NO_HEM_UP_TO"

    # Decide `hem_binary_hc50_50uM` with strict conflict checking
    hc50_bins = [d["bin"] for d in strict_hc50_obs if math.isfinite(d["bin"])]
    nh_bins = [0.0 for c, is_below in nonhem_bounds if (c > 50.0 if is_below else c >= 50.0)]
    mhc_bins = [d["bin"] for d in mhc_obs if math.isfinite(d["bin"])]

    all_def_bins = set(hc50_bins + pct_bins + nh_bins + mhc_bins)
    if len(all_def_bins) > 1:
        res["hem_endpoint_conflict"] = 1

    if hc50_bins:
        if len(set(hc50_bins)) == 1:
            res["hem_binary_hc50_50uM"] = hc50_bins[0]
            res["hem_binary_source"] = "Strict_HC50"
        else:
            # Conflicting HC50 measurements across studies/RBCs -> leave indeterminate (conservative)
            res["hem_binary_hc50_50uM"] = float("nan")
            res["hem_binary_source"] = "Conflict_HC50"
    elif pct_bins:
        if len(set(pct_bins)) == 1:
            res["hem_binary_hc50_50uM"] = pct_bins[0]
            res["hem_binary_source"] = "Monotonic_Pct_Bound"
        else:
            res["hem_binary_hc50_50uM"] = float("nan")
            res["hem_binary_source"] = "Conflict_Pct"
    elif nh_bins:
        res["hem_binary_hc50_50uM"] = 0.0
        res["hem_binary_source"] = "NoHem_Dose_Bound_ge50uM"
    elif mhc_bins:
        res["hem_binary_hc50_50uM"] = 0.0
        res["hem_binary_source"] = "MHC_HC10_gt50uM_Monotonic"

    # Qualitative-only label preserved separately (NEVER fills hem_binary_hc50_50uM)
    low = raw.lower()
    if any(k in low for k in ["no hemolysis", "no hemolytic", "not hemolytic", "non-hemolytic", "nonhemolytic", "negligible hemolysis"]):
        res["hem_qual_label"] = "Qual_NonHemolytic"
    elif any(k in low for k in ["strong hemolytic", "strongly hemolytic", "highly hemolytic", "potent hemolytic", "high hemolytic"]):
        res["hem_qual_label"] = "Qual_Hemolytic"
    return res


def parse_cytotoxicity_entry(text: str, mw_da: float) -> dict[str, Any]:
    """Strict cytotoxicity parser rescuing explicit negative findings and separating dose-free qualitative notes."""
    raw = str(text or "").strip().translate(SUBSCRIPT_TRANS)
    raw_no_ref = _strip_ref_prefixes(raw)
    if not raw_no_ref or (NO_CYT_INFO_RE.match(raw_no_ref) and not HAS_CONC_OR_METRIC_RE.search(raw_no_ref)):
        return {
            "cyt_tested": 0,
            "cyt_state": "Untested_or_Unrecorded",
            "cyt_cc50_uM": float("nan"),
            "cyt_cc50_right_censored": 0,
            "cyt_cc50_is_exact_point": 0,
            "cyt_noncyt_bound_uM": float("nan"),
            "cyt_binary_cc50_50uM": float("nan"),
        }
    hits = []
    for m in NAMED_TOX_RE.finditer(raw):
        met = m.group("metric").upper()
        if met not in {"CC50", "IC50", "EC50", "LC50", "LD50"}:
            continue
        op = m.group("op")
        v1 = float(m.group("v1"))
        v2_s = m.group("v2")
        is_rng = 1 if v2_s else 0
        is_app = 1 if op in {"~", "≈"} else 0
        v_lo = min(v1, float(v2_s)) if v2_s else v1
        v_hi = max(v1, float(v2_s)) if v2_s else v1
        val = math.sqrt(v_lo * v_hi) if (is_rng and v_lo > 0 and v_hi > 0) else v1
        u_s = re.sub(r"\s+", "", m.group("unit"))
        uM, _ = convert_conc_to_uM(val, u_s, mw_da)
        lo_uM, _ = convert_conc_to_uM(v_lo, u_s, mw_da)
        hi_uM, _ = convert_conc_to_uM(v_hi, u_s, mw_da)
        if math.isfinite(uM) and 0 < uM <= 1e6:
            rc = 1 if op in {">", ">=", "≥"} else 0
            lc = 1 if op in {"<", "<=", "≤"} else 0
            b = classify_interval_threshold(lo_uM, hi_uM, lc, rc, 50.0, is_app)
            hits.append((met, uM, rc, lc, is_rng, is_app, b))
    if hits:
        hits.sort(key=lambda t: t[1])
        _, uM, rc, lc, is_rng, is_app, b = hits[len(hits) // 2]
        return {
            "cyt_tested": 1,
            "cyt_state": "Tested_Quant_CC50_IC50",
            "cyt_cc50_uM": round(uM, 6),
            "cyt_cc50_right_censored": rc,
            "cyt_cc50_is_exact_point": 1 if (rc == 0 and lc == 0 and is_rng == 0 and is_app == 0) else 0,
            "cyt_noncyt_bound_uM": float("nan"),
            "cyt_binary_cc50_50uM": b,
        }
    for rx in (NO_CYT_DOSE_RE, NO_CYT_DOSE_REV_RE):
        m_na = rx.search(raw)
        if m_na:
            c1 = float(m_na.group("c1"))
            c2_s = m_na.groupdict().get("c2")
            c_max = max(c1, float(c2_s)) if c2_s else c1
            u_s = re.sub(r"\s+", "", m_na.group("unit"))
            uM, _ = convert_conc_to_uM(c_max, u_s, mw_da)
            if math.isfinite(uM) and 0 < uM <= 1e6:
                return {
                    "cyt_tested": 1,
                    "cyt_state": "Tested_NoCyt_Dose_Bound",
                    "cyt_cc50_uM": float("nan"),
                    "cyt_cc50_right_censored": 1,
                    "cyt_cc50_is_exact_point": 0,
                    "cyt_noncyt_bound_uM": round(uM, 6),
                    "cyt_binary_cc50_50uM": 0.0 if uM >= 50.0 else float("nan"),
                }
    return {
        "cyt_tested": 1,
        "cyt_state": "Tested_Qualitative_NoDose",
        "cyt_cc50_uM": float("nan"),
        "cyt_cc50_right_censored": 0,
        "cyt_cc50_is_exact_point": 0,
        "cyt_noncyt_bound_uM": float("nan"),
        "cyt_binary_cc50_50uM": float("nan"),
    }


def norm_c_term(val: Any) -> str:
    s = str(val or "").strip().lower()
    if not s or "not included" in s or "not found" in s or "unknown" in s or "no specific" in s or s == "nan":
        return "Unannotated"
    if "amid" in s:
        return "Amidated"
    if s in {"free", "none"}:
        return "Free"
    return "Other_Modified"


def norm_n_term(val: Any) -> str:
    s = str(val or "").strip().lower()
    if not s or "not included" in s or "not found" in s or "unknown" in s or "no specific" in s or s == "nan":
        return "Unannotated"
    if "acetyl" in s:
        return "Acetylated"
    if s in {"free", "none"}:
        return "Free"
    return "Other_Modified"


def norm_topology(val: Any) -> str:
    s = str(val or "").strip().lower()
    if not s or "not included" in s or "not found" in s or "unknown" in s or s == "nan":
        return "Unannotated"
    if "cyclic" in s:
        return "Cyclic"
    if "branch" in s:
        return "Branched"
    if "linear" in s:
        return "Linear"
    return "Other"


def norm_stereo(val: Any) -> str:
    s = str(val or "").strip().lower()
    if not s or "not included" in s or "not found" in s or "unknown" in s or s == "nan":
        return "Unannotated"
    if s in {"l", "l-only", "l_only"}:
        return "L_only"
    if "d" in s or "mix" in s:
        return "D_or_Mixed"
    return "Other"


def make_chem_entity_key(seq: str, c_st: str, n_st: str, ste_st: str, top_st: str) -> str:
    return f"{seq}|C:{c_st}|N:{n_st}|S:{ste_st}|T:{top_st}"


# ---------------------------------------------------------------------------
# Curate DRAMP 5.0 (general + clinical mutually exclusive audit)
# ---------------------------------------------------------------------------

def curate_dramp5() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    gen = pd.read_excel(DATA_RAW / "dramp5_general_amps.xlsx")
    n_raw = len(gen)
    n_blank_id = int(gen["DRAMP_ID"].isna().sum())
    gen["dramp_id"] = [
        str(v).strip() if pd.notna(v) and str(v).strip() else f"DRAMP_ROW{idx}"
        for idx, v in enumerate(gen["DRAMP_ID"])
    ]

    ledger, ledger_sha256 = load_primary_source_corrections()
    seq_mod_ov = ledger.get("sequence_and_modification_overrides", {})
    hem_ov = ledger.get("hemolysis_overrides", {})
    assay_ov_map: dict[tuple[str, str], dict[str, Any]] = {
        (str(e["dramp_id"]), str(e["target_species"])): e
        for e in ledger.get("target_assay_overrides", [])
    }
    applied_seq_mod: set[str] = set()
    applied_hem: set[str] = set()
    applied_assay: set[tuple[str, str]] = set()

    act_raw = gen["Activity"].fillna("").astype(str)
    n_typo_antimrobial = int(act_raw.str.contains("Antimrobial", case=False, regex=False).sum())
    n_typo_anitifungal = int(act_raw.str.contains("Anitifungal", case=False, regex=False).sum())
    n_fullwidth_comma = int(act_raw.str.contains("，", regex=False).sum())
    n_ref_in_activity = int(act_raw.str.contains(r"\[Ref", case=False, regex=True).sum())

    rows_peptides: list[dict[str, Any]] = []
    rows_assays: list[dict[str, Any]] = []

    for _, r in gen.iterrows():
        did = str(r["dramp_id"])
        seq_raw = str(r["Sequence"] or "").strip()
        # Preserve detection of lowercase D-amino-acid notation in raw Sequence if Stereochemistry unannotated
        has_lower_aa = any("a" <= ch <= "z" for ch in seq_raw)
        seq_clean = re.sub(r"\s+", "", seq_raw.upper())

        c_st = norm_c_term(r.get("C-terminal_Modification"))
        n_st = norm_n_term(r.get("N-terminal_Modification"))
        top_st = norm_topology(r.get("Linear/Cyclic/Branched"))
        ste_st = norm_stereo(r.get("Stereochemistry"))
        if ste_st == "Unannotated" and has_lower_aa:
            ste_st = "D_or_Mixed"

        primary_audit_status = "Archival_Unmodified"
        if did in seq_mod_ov:
            ov_sm = seq_mod_ov[did]
            seq_clean = str(ov_sm["sequence"]).strip().upper()
            c_st = str(ov_sm["c_term_status"])
            n_st = str(ov_sm["n_term_status"])
            ste_st = str(ov_sm["stereo_status"])
            top_st = str(ov_sm["topology_status"])
            primary_audit_status = f"Primary_Corrected_{ov_sm['source_key']}"
            applied_seq_mod.add(did)

        is_canon = int(4 <= len(seq_clean) <= 150 and all(ch in AA_SET for ch in seq_clean))
        other_mod = str(r.get("Other_Modifications") or "").strip().lower()
        has_other_mod = int(
            bool(other_mod)
            and not any(k in other_mod for k in ["none", "not found", "not included", "unknown", "no specific", "nan"])
        )
        chem_key = make_chem_entity_key(seq_clean, c_st, n_st, ste_st, top_st)
        is_known_chem = int(c_st != "Unannotated" and ste_st != "Unannotated" and top_st != "Unannotated")

        c_amid = c_st == "Amidated"
        n_acet = n_st == "Acetylated"

        if is_canon:
            desc = compute_peptide_descriptors(seq_clean, c_amidated=c_amid, n_acetylated=n_acet)
            mw_da = desc["mw_da"]
        else:
            mw_da = peptide_mol_weight_da(seq_clean, c_amidated=c_amid, n_acetylated=n_acet)
            desc = {"seq_len": float(len(seq_clean)), "mw_da": mw_da}

        act_s = str(r.get("Activity") or "").replace("，", ",")
        act_s = re.sub(r"Antimrobial", "Antimicrobial", act_s, flags=re.IGNORECASE)
        act_s = re.sub(r"Anitifungal", "Antifungal", act_s, flags=re.IGNORECASE)
        act_low = act_s.lower()

        flag_ab = int(any(k in act_low for k in ["antibacterial", "anti-gram+", "anti-gram-", "anti-gram"]))
        flag_gp = int("anti-gram+" in act_low or "gram-positive" in act_low)
        flag_gn = int("anti-gram-" in act_low or "gram-negative" in act_low)
        flag_af = int("antifungal" in act_low)
        flag_av = int("antiviral" in act_low)
        flag_ac = int("anticancer" in act_low or "anti-cancer" in act_low or "antitumor" in act_low)

        ref_info = parse_dramp_reference_map(r.get("Pubmed_ID"), r.get("Reference"))
        hem = parse_hemolysis_entry(r.get("Hemolytic_activity"), mw_da, ref_info=ref_info)
        if did in hem_ov:
            ov_h = hem_ov[did]
            for k_h in [
                "hem_tested", "hem_state", "hem_metric",
                "hem_strict_hc50_uM", "hem_strict_hc50_low_uM", "hem_strict_hc50_high_uM",
                "hem_strict_hc50_right_censored", "hem_strict_hc50_left_censored",
                "hem_strict_hc50_is_range", "hem_strict_hc50_is_approx",
                "hem_strict_hc50_is_exact_point", "hem_binary_hc50_50uM", "hem_binary_source",
            ]:
                if k_h in ov_h:
                    hem[k_h] = float("nan") if ov_h[k_h] is None else ov_h[k_h]
            primary_audit_status = f"Primary_{ov_h['action']}_{ov_h['source_key']}"
            applied_hem.add(did)

        cyt = parse_cytotoxicity_entry(r.get("Cytotoxicity"), mw_da)
        orig = classify_origin(r.get("Source"), r.get("Family"), r.get("Name"))

        assays = parse_dramp_target_assays(did, seq_clean, mw_da, r.get("Target_Organism"), ref_info=ref_info)
        for a in assays:
            ov_key = (did, str(a["target_species"]))
            if ov_key in assay_ov_map:
                ov_a = assay_ov_map[ov_key]
                op_new = str(ov_a["operator"])
                v_new = float(ov_a["value_raw"])
                u_new = str(ov_a["unit_raw"])
                uM_new, ufam_new = convert_conc_to_uM(v_new, u_new, mw_da)
                is_rc_new = 1 if op_new in {">", ">=", "≥"} else 0
                is_rc_strict_new = 1 if op_new == ">" else 0
                is_lc_new = 1 if op_new in {"<", "<=", "≤"} else 0
                is_ex_new = 1 if (is_rc_new == 0 and is_lc_new == 0) else 0
                a["operator"] = op_new
                a["value_raw"] = round(v_new, 6)
                a["unit_raw"] = u_new
                a["unit_family"] = ufam_new
                a["value_uM"] = round(uM_new, 6)
                a["val_low_uM"] = round(uM_new, 6)
                a["val_high_uM"] = round(uM_new, 6)
                a["log10_value_uM"] = round(math.log10(uM_new), 6)
                a["is_right_censored"] = is_rc_new
                a["is_left_censored"] = is_lc_new
                a["is_range"] = 0
                a["is_approx"] = 0
                a["is_exact_uncensored"] = is_ex_new
                a["definite_active_16uM"] = classify_interval_threshold(
                    uM_new, uM_new, is_lc_new, is_rc_new, 16.0, 0, right_strict=is_rc_strict_new
                )
                a["definite_active_32uM"] = classify_interval_threshold(
                    uM_new, uM_new, is_lc_new, is_rc_new, 32.0, 0, right_strict=is_rc_strict_new
                )
                a["primary_audit_corrected"] = 1
                applied_assay.add(ov_key)
            else:
                a["primary_audit_corrected"] = 0
            a["chem_entity_key"] = chem_key
            a["is_known_chem_state"] = is_known_chem
            a["is_canonical_20aa"] = is_canon
            a["origin_class"] = orig
            a["c_term_status"] = c_st
            a["n_term_status"] = n_st
            a["topology_status"] = top_st
            a["stereo_status"] = ste_st
            a["record_min_pub_year"] = ref_info["min_pub_year"]
            a["record_max_pub_year"] = ref_info["max_pub_year"]
            a["pub_year_spans_2018"] = ref_info["pub_year_spans_2018"]
            rows_assays.append(a)

        rec: dict[str, Any] = {
            "dramp_id": did,
            "sequence": seq_clean,
            "chem_entity_key": chem_key,
            "primary_audit_status": primary_audit_status,
            "is_known_chem_state": is_known_chem,
            "is_canonical_20aa": is_canon,
            "name": str(r.get("Name") or "")[:120],
            "source_raw": str(r.get("Source") or "")[:140],
            "origin_class": orig,
            "is_synthetic": int(orig == "Synthetic"),
            "family_raw": str(r.get("Family") or "")[:120],
            "c_term_status": c_st,
            "n_term_status": n_st,
            "topology_status": top_st,
            "stereo_status": ste_st,
            "has_other_mod": has_other_mod,
            "is_c_amidated": int(c_amid),
            "is_n_acetylated": int(n_acet),
            "is_cyclic": int(top_st == "Cyclic"),
            "has_d_aa": int(ste_st == "D_or_Mixed"),
            "pub_year": ref_info["min_pub_year"],
            "pub_year_max": ref_info["max_pub_year"],
            "pub_year_spans_2018": ref_info["pub_year_spans_2018"],
            "n_refs": ref_info["n_refs"],
            "flag_antibacterial": flag_ab,
            "flag_antigram_pos": flag_gp,
            "flag_antigram_neg": flag_gn,
            "flag_antifungal": flag_af,
            "flag_antiviral": flag_av,
            "flag_anticancer": flag_ac,
            "n_parsed_target_assays": len(assays),
            "has_quant_bacteria_assay": int(any(a["target_kingdom"] == "Bacteria" and a["is_mic_metric"] == 1 for a in assays)),
            "has_quant_fungi_assay": int(any(a["target_kingdom"] == "Fungi" and a["is_mic_metric"] == 1 for a in assays)),
            "has_quant_plant_fungi_assay": int(any(a["target_group"] == "Fungi_Filamentous_Plant" and a["is_mic_metric"] == 1 for a in assays)),
            "pubmed_id": str(r.get("Pubmed_ID") or "")[:60],
        }
        rec.update(hem)
        rec.update(cyt)
        rec.update(desc)
        rows_peptides.append(rec)

    assert applied_seq_mod == set(seq_mod_ov.keys()), f"Unapplied seq/mod overrides: {set(seq_mod_ov.keys()) - applied_seq_mod}"
    assert applied_hem == set(hem_ov.keys()), f"Unapplied hemolysis overrides: {set(hem_ov.keys()) - applied_hem}"
    assert applied_assay == set(assay_ov_map.keys()), f"Unapplied target assay overrides: {set(assay_ov_map.keys()) - applied_assay}"

    pep_df = pd.DataFrame(rows_peptides)
    assay_df = pd.DataFrame(rows_assays)

    # Mutually exclusive clinical-stage categorization (no substring overlap)
    clin = pd.read_excel(DATA_RAW / "dramp5_clinical_amps.xlsx")
    def _clin_cat(val: Any) -> str:
        s = str(val or "").strip().lower()
        if s in {"in market", "proved by fda"} or "fda approved" in s or "approved" in s:
            return "Approved_or_In_Market"
        if "failure" in s or "suspended" in s or "terminated" in s or "discontinued" in s:
            return "PhaseIII_Failed_or_Suspended"
        if "phase iii" in s:
            return "Phase_III_Active_or_Unspecified"
        if "phase ii" in s:
            return "Phase_II"
        if "pre-phase i" in s or "preclinical" in s or "lead optimization" in s:
            return "Preclinical_or_Lead"
        if "phase i" in s:
            return "Phase_I"
        return "Unknown"

    clin_cats = clin["Stage_of_development"].map(_clin_cat)
    act_cl = clin["Activity"].fillna("").astype(str).str.lower()
    clin_summary = {
        "n_clinical_records": int(len(clin)),
        "mutually_exclusive_stage_counts": {str(k): int(v) for k, v in clin_cats.value_counts().items()},
        "n_antifungal_indicated": int(act_cl.str.contains(r"antifung|antifug|candid", regex=True).sum()),
        "n_antibacterial_indicated": int(act_cl.str.contains(r"antibact|gram", regex=True).sum()),
    }

    # Multi-chemistry sequence group count (audit)
    canon_pep = pep_df.loc[pep_df["is_canonical_20aa"] == 1]
    seq_chem_n = canon_pep.groupby("sequence")["chem_entity_key"].nunique()
    n_multi_chem_seqs = int((seq_chem_n > 1).sum())

    audit = {
        "dramp5_general_raw_rows": n_raw,
        "dramp5_blank_id_reconciled": n_blank_id,
        "primary_source_corrections_applied": {
            "ledger_path": "protocol/primary_source_corrections.json",
            "ledger_sha256": ledger_sha256,
            "n_sequence_and_mod_overrides": len(applied_seq_mod),
            "n_hemolysis_overrides": len(applied_hem),
            "n_target_assay_overrides": len(applied_assay),
            "hemolysis_override_ids": sorted(applied_hem),
            "sequence_mod_override_ids": sorted(applied_seq_mod),
        },
        "dramp5_canonical_20aa_rows": int(pep_df["is_canonical_20aa"].sum()),
        "dramp5_unique_canonical_sequences": int(canon_pep["sequence"].nunique()),
        "dramp5_unique_chem_entities": int(canon_pep["chem_entity_key"].nunique()),
        "dramp5_sequences_with_multiple_chem_states": n_multi_chem_seqs,
        "dramp5_activity_typos_fixed": {
            "Antimrobial": n_typo_antimrobial,
            "Anitifungal": n_typo_anitifungal,
            "fullwidth_comma": n_fullwidth_comma,
            "ref_leaked_in_activity": n_ref_in_activity,
        },
        "dramp5_pub_year_parsed": int(pep_df["pub_year"].notna().sum()),
        "dramp5_pub_year_le_2018_clean": int(((pep_df["pub_year"] <= 2018) & (pep_df["pub_year_spans_2018"] == 0)).sum()),
        "dramp5_pub_year_ge_2019": int((pep_df["pub_year"] >= 2019).sum()),
        "dramp5_pub_year_spans_2018": int(pep_df["pub_year_spans_2018"].sum()),
        "dramp5_hemolysis_states": {str(k): int(v) for k, v in pep_df["hem_state"].value_counts().items()},
        "dramp5_hemolysis_binary_hc50_50uM_counts": {
            "toxic_1": int((pep_df["hem_binary_hc50_50uM"] == 1.0).sum()),
            "non_toxic_0": int((pep_df["hem_binary_hc50_50uM"] == 0.0).sum()),
            "indeterminate_or_untested": int(pep_df["hem_binary_hc50_50uM"].isna().sum()),
            "endpoint_conflicts": int(pep_df["hem_endpoint_conflict"].sum()),
        },
        "dramp5_hemolysis_binary_sources": {str(k): int(v) for k, v in pep_df.loc[pep_df["hem_binary_hc50_50uM"].notna(), "hem_binary_source"].value_counts().items()},
        "dramp5_cytotoxicity_states": {str(k): int(v) for k, v in pep_df["cyt_state"].value_counts().items()},
        "dramp5_origin_counts": {str(k): int(v) for k, v in pep_df["origin_class"].value_counts().items()},
        "dramp5_parsed_target_assays_all_metrics": int(len(assay_df)),
        "dramp5_parsed_target_assays_strict_mic": int((assay_df["is_mic_metric"] == 1).sum()),
        "dramp5_parsed_assays_by_group": {str(k): int(v) for k, v in assay_df["target_group"].value_counts().items()},
        "dramp5_parsed_assays_by_kingdom": {str(k): int(v) for k, v in assay_df["target_kingdom"].value_counts().items()},
        "dramp5_parsed_assays_censoring": {
            "exact_point": int(assay_df["is_exact_uncensored"].sum()),
            "right_censored": int(assay_df["is_right_censored"].sum()),
            "left_censored": int(assay_df["is_left_censored"].sum()),
            "range": int(assay_df["is_range"].sum()),
            "approx": int(assay_df["is_approx"].sum()),
        },
        "dramp5_clinical_catalog": clin_summary,
    }
    return pep_df, assay_df, audit


# ---------------------------------------------------------------------------
# Curate GRAMPA (preserving DRAMP source overlap flag & chemistry tags)
# ---------------------------------------------------------------------------

def curate_grampa() -> tuple[pd.DataFrame, dict[str, Any]]:
    g = pd.read_csv(DATA_RAW / "grampa.csv")
    n_raw = len(g)
    g["sequence"] = g["sequence"].fillna("").astype(str).str.strip().str.upper()
    g["is_canonical_20aa"] = g["sequence"].map(lambda s: int(4 <= len(s) <= 150 and all(ch in AA_SET for ch in s)))

    classified = g["bacterium"].fillna("").astype(str).map(classify_target_organism)
    g["target_species"] = [c[0] for c in classified]
    g["target_group"] = [c[1] for c in classified]
    g["target_kingdom"] = g["target_group"].map(target_kingdom)

    n_non_microbial = int((g["target_group"] == "Non_Microbial").sum())
    n_unknown_target = int((g["target_group"] == "Unknown").sum())
    n_oomycete = int((g["target_kingdom"] == "Oomycete").sum())
    n_eligible_microbial = int(g["target_kingdom"].isin(["Bacteria", "Fungi"]).sum())

    # GRAMPA stores value = log10(MIC in uM) despite unit == 'uM'
    g_clean = g.loc[
        (g["is_canonical_20aa"] == 1)
        & (g["target_kingdom"].isin(["Bacteria", "Fungi"]))
        & (g["value"].notna())
        & (g["value"] >= -5.0)
        & (g["value"] <= 6.0)
    ].copy()
    n_canonical_or_range_excl = int(n_eligible_microbial - len(g_clean))
    g_clean["log10_mic_uM"] = g_clean["value"].astype(float)
    g_clean["value_uM"] = 10.0 ** g_clean["log10_mic_uM"]
    has_mod_info = g_clean["datasource_has_modifications"].fillna(False).astype(bool)
    n_unknown_mod_source = int((~has_mod_info).sum())
    g_clean["datasource_has_modifications_int"] = has_mod_info.astype(int)
    g_clean["is_c_amidated"] = np.where(has_mod_info, g_clean["has_cterminal_amidation"].fillna(False).astype(int), 0)
    g_clean["is_modified_int"] = np.where(has_mod_info, g_clean["is_modified"].fillna(False).astype(int), 0)
    g_clean["c_term_status"] = np.where(
        ~has_mod_info,
        "Unannotated",
        np.where(
            g_clean["is_c_amidated"] == 1,
            "Amidated",
            np.where(g_clean["is_modified_int"] == 0, "Free", "Other_Modified"),
        ),
    )
    g_clean["n_term_status"] = np.where(~has_mod_info, "Unannotated", np.where(g_clean["is_modified_int"] == 0, "Free", "Unannotated"))
    g_clean["stereo_status"] = np.where(~has_mod_info, "Unannotated", np.where(g_clean["is_modified_int"] == 0, "L_only", "Unannotated"))
    g_clean["topology_status"] = np.where(~has_mod_info, "Unannotated", np.where(g_clean["is_modified_int"] == 0, "Linear", "Unannotated"))
    g_clean["chem_entity_key"] = [
        make_chem_entity_key(s, c, n, st, tp)
        for s, c, n, st, tp in zip(
            g_clean["sequence"],
            g_clean["c_term_status"],
            g_clean["n_term_status"],
            g_clean["stereo_status"],
            g_clean["topology_status"],
        )
    ]
    g_clean["is_from_dramp"] = (g_clean["database"].fillna("").astype(str).str.upper() == "DRAMP").astype(int)

    keep_cols = [
        "sequence", "chem_entity_key", "bacterium", "strain", "target_species", "target_group",
        "target_kingdom", "value_uM", "log10_mic_uM", "database", "is_from_dramp",
        "datasource_has_modifications_int", "is_modified_int", "is_c_amidated",
        "c_term_status", "n_term_status", "stereo_status", "topology_status",
    ]
    g_clean = g_clean[keep_cols].reset_index(drop=True)

    audit = {
        "grampa_raw_rows": n_raw,
        "grampa_non_microbial_cancer_cell_rows_excluded": n_non_microbial,
        "grampa_oomycete_rows_separated": n_oomycete,
        "grampa_unmapped_target_rows_excluded": n_unknown_target,
        "grampa_canonical_or_range_rows_excluded": n_canonical_or_range_excl,
        "grampa_unknown_mod_source_rows": n_unknown_mod_source,
        "grampa_curated_rows": int(len(g_clean)),
        "grampa_curated_rows_excl_dramp": int((g_clean["is_from_dramp"] == 0).sum()),
        "grampa_unique_sequences": int(g_clean["sequence"].nunique()),
        "grampa_unique_chem_entities": int(g_clean["chem_entity_key"].nunique()),
        "grampa_by_database": {str(k): int(v) for k, v in g_clean["database"].value_counts().items()},
        "grampa_by_target_group": {str(k): int(v) for k, v in g_clean["target_group"].value_counts().items()},
    }
    return g_clean, audit


# ---------------------------------------------------------------------------
# Curate Hemolytik with Strict Endpoint & Chemical-Entity Keys
# ---------------------------------------------------------------------------

def curate_hemolytik() -> tuple[pd.DataFrame, dict[str, Any]]:
    with zipfile.ZipFile(DATA_RAW / "hemolytik_v1.zip") as zf:
        main_name = [n for n in zf.namelist() if n.endswith("/main_mysql.csv")][0]
        act_name = [n for n in zf.namelist() if n.endswith("/act_mysql.csv")][0]
        mdf = pd.read_csv(zf.open(main_name))
        adf = pd.read_csv(zf.open(act_name))

    m = mdf.merge(adf[["id", "HC50", "MHC", "LD50", "EC50", "LC50", "IC50", "NH"]], on="id", how="left")
    n_raw = len(m)
    rows: list[dict[str, Any]] = []
    for _, r in m.iterrows():
        seq_raw = str(r.get("seq") or "").strip()
        seq = re.sub(r"\s+", "", seq_raw.upper())
        is_canon = int(4 <= len(seq) <= 150 and all(ch in AA_SET for ch in seq))

        c_st = norm_c_term(r.get("cter"))
        n_st = norm_n_term(r.get("nter"))
        top_st = norm_topology(r.get("lyn_cyc"))
        ste_st = norm_stereo(r.get("ldmix"))
        non_nat_s = str(r.get("non_nat") or "").strip().lower()
        has_non_nat = int(bool(non_nat_s) and non_nat_s not in {"nan", "none", "no", "natural"})
        chem_key = make_chem_entity_key(seq, c_st, n_st, ste_st, top_st)
        is_known_chem = int(c_st != "Unannotated" and ste_st != "Unannotated" and top_st != "Unannotated")

        c_amid = c_st == "Amidated"
        n_acet = n_st == "Acetylated"
        mw_da = peptide_mol_weight_da(seq, c_amidated=c_amid, n_acetylated=n_acet) if is_canon else float("nan")

        # Build labeled activity text preserving column endpoint identity
        parts: list[str] = []
        for col in ["HC50", "EC50", "LC50", "LD50", "IC50", "MHC"]:
            v = r.get(col)
            if pd.notna(v) and str(v).strip() not in {"", "nan", "NaN", "None"}:
                sv = str(v).strip()
                if not re.search(rf"\b{col}\b", sv, flags=re.IGNORECASE):
                    sv = f"{col}={sv}"
                parts.append(sv)
        for col in ["activity", "NH"]:
            v = r.get(col)
            if pd.notna(v) and str(v).strip() not in {"", "nan", "NaN", "None"}:
                parts.append(str(v).strip())
        act_blob = " ; ".join(parts)

        parsed = parse_hemolysis_entry(act_blob, mw_da)
        # NOTE: Do NOT silently overwrite `hem_binary_hc50_50uM = 0.0` from dose-free `non_hem` flag
        nh_flag = str(r.get("non_hem") or "").strip().lower()
        if nh_flag in {"yes", "1", "non-hemolytic", "true"} and not parsed["hem_qual_label"]:
            parsed["hem_qual_label"] = "Qual_NonHemolytic"

        rows.append({
            "hemolytik_id": str(r.get("id")),
            "pmid": str(r.get("pmid") or ""),
            "year": pd.to_numeric(r.get("year"), errors="coerce"),
            "sequence": seq,
            "chem_entity_key": chem_key,
            "is_known_chem_state": is_known_chem,
            "c_term_status": c_st,
            "n_term_status": n_st,
            "topology_status": top_st,
            "stereo_status": ste_st,
            "has_non_nat": has_non_nat,
            "is_canonical_20aa": is_canon,
            "rbc_source": str(r.get("source") or ""),
            "origin_raw": str(r.get("origin") or "")[:120],
            "activity_raw": act_blob[:220],
            "is_c_amidated": int(c_amid),
            "is_n_acetylated": int(n_acet),
            "mw_da": mw_da,
            **parsed,
        })
    hdf = pd.DataFrame(rows)
    h_canon = hdf.loc[(hdf["is_canonical_20aa"] == 1) & (hdf["has_non_nat"] == 0)].copy().reset_index(drop=True)
    h_canon_all = hdf.loc[hdf["is_canonical_20aa"] == 1].copy().reset_index(drop=True)
    audit = {
        "hemolytik_raw_rows": n_raw,
        "hemolytik_canonical_all_rows": int(len(h_canon_all)),
        "hemolytik_canonical_natural_aa_rows": int(len(h_canon)),
        "hemolytik_unique_sequences": int(h_canon["sequence"].nunique()),
        "hemolytik_unique_chem_entities": int(h_canon["chem_entity_key"].nunique()),
        "hemolytik_states": {str(k): int(v) for k, v in h_canon["hem_state"].value_counts().items()},
        "hemolytik_binary_hc50_50uM_counts": {
            "toxic_1": int((h_canon["hem_binary_hc50_50uM"] == 1.0).sum()),
            "non_toxic_0": int((h_canon["hem_binary_hc50_50uM"] == 0.0).sum()),
            "indeterminate_or_dosefree": int(h_canon["hem_binary_hc50_50uM"].isna().sum()),
        },
    }
    return h_canon, audit


def main() -> None:
    # Load prior curated snapshot if present
    prev_dramp = pd.read_parquet(DATA_CURATED / "dramp5_peptides.parquet") if (DATA_CURATED / "dramp5_peptides.parquet").exists() else None

    print("[02] Curating DRAMP 5.0 ...", flush=True)
    pep_df, assay_df, d_audit = curate_dramp5()
    print("[02] Curating GRAMPA ...", flush=True)
    grampa_df, g_audit = curate_grampa()
    print("[02] Curating Hemolytik ...", flush=True)
    hem_df, h_audit = curate_hemolytik()

    # Compare naive baseline regexes against structured parsers for curation summary
    gen_raw = pd.read_excel(DATA_RAW / "dramp5_general_amps.xlsx")
    naive_no_hem = gen_raw["Hemolytic_activity"].fillna("").astype(str).str.contains(
        r"no hemolysis|no hemolytic information|not found|not included|not available|unknown|no data|^\s*$",
        case=False, regex=True,
    )
    naive_no_cyt = gen_raw["Cytotoxicity"].fillna("").astype(str).str.contains(
        r"no cytotoxicity|not found|not included|not available|unknown|no data|^\s*$",
        case=False, regex=True,
    )
    naive_years = gen_raw["Reference"].fillna("").astype(str).map(
        lambda s: float(min([int(y) for y in re.findall(r"\b(19[6-9]\d|20[0-2]\d)\b", s) if 1960 <= int(y) <= 2026], default=0)) or float("nan")
    )
    change_audit: dict[str, Any] = {
        "hem_untested_naive_count": int(naive_no_hem.sum()),
        "hem_untested_structured_count": int((pep_df["hem_tested"] == 0).sum()),
        "hem_rescued_explicit_negatives": int((naive_no_hem & (pep_df["hem_tested"] == 1)).sum()),
        "hem_newly_recognized_sentinels_e_g_ref_not_found": int(((~naive_no_hem) & (pep_df["hem_tested"] == 0)).sum()),
        "cyt_untested_naive_count": int(naive_no_cyt.sum()),
        "cyt_untested_structured_count": int((pep_df["cyt_tested"] == 0).sum()),
        "cyt_rescued_explicit_negatives": int((naive_no_cyt & (pep_df["cyt_tested"] == 1)).sum()),
        "cyt_newly_recognized_sentinels": int(((~naive_no_cyt) & (pep_df["cyt_tested"] == 0)).sum()),
        "pub_year_changed_rows_vs_naive": int((naive_years.fillna(-1) != pep_df["pub_year"].fillna(-1)).sum()),
        "pub_year_crossed_2018_from_le_to_gt": int(((naive_years <= 2018) & (pep_df["pub_year"] >= 2019)).sum()),
        "spot_check_records": {},
    }
    for rid in ["DRAMP04011", "DRAMP31914", "DRAMP02427", "DRAMP02428", "DRAMP03024", "DRAMP21337", "DRAMP33694", "DRAMP39048", "DRAMP39022", "DRAMP30344", "DRAMP29092"]:
        sub = pep_df.loc[pep_df["dramp_id"] == rid]
        if len(sub) > 0:
            rr = sub.iloc[0]
            change_audit["spot_check_records"][rid] = {
                "hem_tested": int(rr["hem_tested"]),
                "hem_state": str(rr["hem_state"]),
                "hem_binary_hc50_50uM": None if pd.isna(rr["hem_binary_hc50_50uM"]) else float(rr["hem_binary_hc50_50uM"]),
                "cyt_tested": int(rr["cyt_tested"]),
                "cyt_state": str(rr["cyt_state"]),
                "pub_year": None if pd.isna(rr["pub_year"]) else int(rr["pub_year"]),
                "pub_year_spans_2018": int(rr["pub_year_spans_2018"]),
            }
    a29 = assay_df.loc[assay_df["dramp_id"] == "DRAMP29092"]
    change_audit["spot_check_DRAMP29092_assay_years_by_kingdom"] = {
        str(k): sorted(set(int(y) for y in g["assay_pub_year"].dropna()))
        for k, g in a29.groupby("target_kingdom")
    }
    (DATA_CURATED / "curation_parser_audit.json").write_bytes(
        (json.dumps(change_audit, indent=2) + "\n").encode("utf-8")
    )

    pep_df.to_parquet(DATA_CURATED / "dramp5_peptides.parquet", index=False)
    assay_df.to_parquet(DATA_CURATED / "dramp5_target_assays.parquet", index=False)
    grampa_df.to_parquet(DATA_CURATED / "grampa_mic_assays.parquet", index=False)
    hem_df.to_parquet(DATA_CURATED / "hemolytik_assays.parquet", index=False)

    all_seqs = sorted(
        set(pep_df.loc[pep_df["is_canonical_20aa"] == 1, "sequence"])
        | set(grampa_df["sequence"])
        | set(hem_df["sequence"])
    )
    feat_rows = []
    for s in all_seqs:
        d = compute_peptide_descriptors(s, c_amidated=False, n_acetylated=False)
        d["sequence"] = s
        feat_rows.append(d)
    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_parquet(DATA_CURATED / "unique_peptide_features.parquet", index=False)

    audit = {
        "schema_version": "2.0",
        "dramp5": d_audit,
        "grampa": g_audit,
        "hemolytik": h_audit,
        "unified_unique_canonical_sequences": int(len(all_seqs)),
        "curation_parser_audit": change_audit,
    }
    (DATA_CURATED / "harmonization_audit.json").write_bytes(
        (json.dumps(audit, indent=2) + "\n").encode("utf-8")
    )
    print(json.dumps(change_audit, indent=2))
    print(f"[02] Saved curated parquet tables ({len(all_seqs):,} unique canonical sequences).")


if __name__ == "__main__":
    main()
