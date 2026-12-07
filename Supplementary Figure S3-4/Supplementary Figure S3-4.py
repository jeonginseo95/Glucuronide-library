# Supplementary Figure S3-4

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import html
from io import StringIO
import locale
import math
from pathlib import Path
import re
import shutil
from urllib.request import urlopen
import warnings
import webbrowser
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
import matplotlib as mpl


# ---- Settings (mode-specific inputs; the same thresholds as R) ----
DATA_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DATA_DIR / "GlcA_figures"
CLASS_REVIEW_PATH = DATA_DIR / "compound_review" / "GlcA_compound_class_review.tsv"
NAME_STANDARDIZATION_PATH = DATA_DIR / "compound_review" / "name_standardization.tsv"
MODE_INPUTS = {
    "pos": ("GlcA_matches_POS_261104.tsv", "GlcA_Reactions_positive_final_library_261102.mgf"),
    "neg": ("GlcA_matches_NEG_261104.tsv", "GlcA_Reactions_negative_final_library_261102.mgf"),
}
HEATMAP_CELL_SIZE = 12.0  # points, for BOTH width and height
CLASS_ORDER = ["Drugs", "Phytochemicals", "Steroids", "Tryptophan metabolites",
               "Fatty acyls", "Environmental chemicals", "Others"]
CLASS_NAME_ALIASES = {"Fatty acids": "Fatty acyls"}
CLASS_COLORS = dict(zip(CLASS_ORDER, ["#4477AA", "#228833", "#AA3377", "#CCBB44",
                                              "#66CCEE", "#EE7733", "#999999"]))
STEROID_SUBGROUP_COLORS = {"Other steroids": "#C98BB2", "Bile acids / derivatives": "#6E2458"}
RODENT_TAXA = {"10088|Mus", "10090|Mus musculus", "10105|Mus minutoides",
               "10114|Rattus", "10116|Rattus norvegicus"}
HUMAN_TAXON = "9606|Homo sapiens"

# The 265 reviewed entries are copied verbatim from the original R dictionary.
# Review notes describe the original curation, not a new structure review.
AUDITED_NAMES_TSV = r"""OriginalCompound	Compound	Class	Subgroup	ReviewStatus	ReviewNote
(S)-(+)-Ketoprofen_MonoGlcUA	(S)-Ketoprofen_MonoGlcUA	Drugs		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
2-(3-Benzoylphenyl)propanic acid_iso1_MonoGlcUA	(S)-Ketoprofen_MonoGlcUA	Drugs		iso_index_pooled_by_request	User-requested name-level pooling: remove iso index after reviewed synonym mapping, including iso-only names. Recount distinct file USIs within each resulting compound and organ/disease; pooling does not establish chromatographic or stereochemical identity.
Atropine_MonoGlcUA	Atropine_MonoGlcUA	Drugs		reviewed	Recognized drug (also plant-derived); drug placement takes precedence.
Azilsartan_MonoGlcUA	Azilsartan_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Carvedilol_MonoGlcUA	Carvedilol_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Diclofenac sodium_MonoGlcUA	Diclofenac_MonoGlcUA	Drugs		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
Diclofenac_MonoGlcUA	Diclofenac_MonoGlcUA	Drugs		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
Furosemide_MonoGlcUA	Furosemide_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Galanthamine_MonoGlcUA	Galantamine_MonoGlcUA	Drugs		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
Gemfibrozil_MonoGlcUA	Gemfibrozil_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Hydroxychloroquine_MonoGlcUA	Hydroxychloroquine_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Ketoprofen_MonoGlcUA	Ketoprofen_MonoGlcUA	Drugs		stereo_review	Encoded aglycone has incomplete stereochemical specification; no merge with a stereospecific counterpart. Original label retained.
Ketorolac_MonoGlcUA	Ketorolac_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
(2-Butyl-4-CHLORO-1-((2'-(1H-TETRAAZOL-5-YL)(1,1'-BIPHENYL)-4-YL)methyl)-1H-IMIDAZOL-5-YL)METHANOL_MonoGlcUA	Losartan_MonoGlcUA	Drugs		reviewed	Aglycone is losartan (C22H23ClN6O); scan 1939 [M+H]+ 599.201551 matches the encoded monoglucuronide.
Mefenamic acid_MonoGlcUA	Mefenamic acid_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Metoclopramide_MonoGlcUA	Metoclopramide_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Metoprolol_MonoGlcUA	Metoprolol_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Naloxone_MonoGlcUA	Naloxone_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Nebivolol_MonoGlcUA	Nebivolol_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Phenolphthalein_MonoGlcUA	Phenolphthalein_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Propanolol_MonoGlcUA	Propranolol_MonoGlcUA	Drugs		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
Quinine_MonoGlcUA	Quinine_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Sulfamethoxazole_MonoGlcUA	Sulfamethoxazole_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Telmisartan_MonoGlcUA	Telmisartan_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Ticagrelor_MonoGlcUA	Ticagrelor_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Venlafaxine_MonoGlcUA	Venlafaxine_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Vidarabine monohydrate_iso1_MonoGlcUA	Vidarabine monohydrate_MonoGlcUA	Drugs		iso_index_pooled_by_request	User-requested name-level pooling: remove iso index after reviewed synonym mapping, including iso-only names. Recount distinct file USIs within each resulting compound and organ/disease; pooling does not establish chromatographic or stereochemical identity.
Zidovudine_MonoGlcUA	Zidovudine_MonoGlcUA	Drugs		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
atenolol_4-hydroxy-3-methoxycinnamic-acid_MonoGlcUA	atenolol_4-hydroxy-3-methoxycinnamic-acid_MonoGlcUA	Drugs		drug_derived_hybrid;multiple_aglycones	SMILES encodes a covalent drug-derived conjugate, not free atenolol/methocarbamol. Retained as its own name; drug-derived hybrids included in Drugs by display policy. Multiple encoded aglycones occur under the cleaned name: 2; different connectivity/site variants. Existing requested name-level pooling retained, with this flag.
atenolol_O-acetyl-mandelic-acid_MonoGlcUA	atenolol_O-acetyl-mandelic-acid_MonoGlcUA	Drugs		drug_derived_hybrid;multiple_aglycones	SMILES encodes a covalent drug-derived conjugate, not free atenolol/methocarbamol. Retained as its own name; drug-derived hybrids included in Drugs by display policy. Multiple encoded aglycones occur under the cleaned name: 2; different connectivity/site variants. Existing requested name-level pooling retained, with this flag.
methocarbamol_2-fluoro(1,1-biphenyl)4-carboxylic-acid_MonoGlcUA	methocarbamol_2-fluoro(1,1-biphenyl)4-carboxylic-acid_MonoGlcUA	Drugs		drug_derived_hybrid	SMILES encodes a covalent drug-derived conjugate, not free atenolol/methocarbamol. Retained as its own name; drug-derived hybrids included in Drugs by display policy.
(+)-Catechin hydrate_iso1_MonoGlcUA	(+)-Catechin hydrate_MonoGlcUA	Phytochemicals		iso_index_pooled_by_request	User-requested name-level pooling: remove iso index after reviewed synonym mapping, including iso-only names. Recount distinct file USIs within each resulting compound and organ/disease; pooling does not establish chromatographic or stereochemical identity.
(-)-Epicatechin_MonoGlcUA	(-)-Epicatechin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
(Z)-Capsaicin_MonoGlcUA	(Z)-Capsaicin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
2,4-Dimethoxycinnamic acid_MonoGlcUA	2,4-Dimethoxycinnamic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
2 Hydroxy 4 methoxyacetophenone_MonoGlcUA	2-Hydroxy-4-methoxyacetophenone_MonoGlcUA	Phytochemicals		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
2-Hydroxy-4-methoxybenzaldehyde_MonoGlcUA	2-Hydroxy-4-methoxybenzaldehyde_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
2-Methoxybenzoic acid_MonoGlcUA	2-Methoxybenzoic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
3 4 Dihydroxybenzaldehyde_MonoGlcUA	3,4-Dihydroxybenzaldehyde_MonoGlcUA	Phytochemicals		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
3,4-Dimethoxybenzoic acid_MonoGlcUA	3,4-Dimethoxybenzoic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
3-Hydroxy-4-methoxycinnamic acid_MonoGlcUA	3-Hydroxy-4-methoxycinnamic acid_MonoGlcUA	Phytochemicals		reviewed;multiple_aglycones	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Multiple encoded aglycones occur under the cleaned name: 2; stereospecific and unspecified forms. Existing requested name-level pooling retained, with this flag.
4-Hydroxycinnamic acid_MonoGlcUA	4-Hydroxycinnamic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
7,8-Dihydroxyflavone_MonoGlcUA	7,8-Dihydroxyflavone_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Acacetin_MonoGlcUA	Acacetin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Baicalein_DiGlcUA	Baicalein_DiGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Baicalein_MonoGlcUA	Baicalein_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Biochanin A_MonoGlcUA	Biochanin A_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Capsaicin_MonoGlcUA	Capsaicin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Carnosic acid_MonoGlcUA	Carnosic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Curcumin_MonoGlcUA	Curcumin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Daidzein_MonoGlcUA	Daidzein_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Diosmin_MonoGlcUA	Diosmin_MonoGlcUA	Phytochemicals		reviewed	Plant-associated natural product; class is an operational grouping. Diosmin also has medicinal use.
Ellagic acid_MonoGlcUA	Ellagic acid_MonoGlcUA	Phytochemicals		reviewed	Plant-associated natural product; encoded structure reviewed.
Equol_MonoGlcUA	Equol_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
4-Hydroxy-3-methoxycinnamic acid_MonoGlcUA	Ferulic acid [E/Z unspecified]_MonoGlcUA	Phytochemicals		stereo_review	Ferulic-acid connectivity, but E/Z geometry is unspecified in SMILES; kept distinct from trans-Ferulic acid.
Formononetin_MonoGlcUA	Formononetin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Genistein_MonoGlcUA	Genistein_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Glycyrrhetinic acid_DiGlcUA	Glycyrrhetinic acid_DiGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Glycyrrhetinic acid_MonoGlcUA	Glycyrrhetinic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Hesperetine_MonoGlcUA	Hesperetin_MonoGlcUA	Phytochemicals		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
Isoeugenol_MonoGlcUA	Isoeugenol_MonoGlcUA	Phytochemicals		reviewed;multiple_aglycones	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Multiple encoded aglycones occur under the cleaned name: 2; stereospecific and unspecified forms. Existing requested name-level pooling retained, with this flag.
Isoliquiritigenin_MonoGlcUA	Isoliquiritigenin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Isoquercitrin_MonoGlcUA	Isoquercitrin_MonoGlcUA	Phytochemicals		reviewed	Plant-associated natural product; encoded structure reviewed.
3??ydroxy????ethoxybenzaldehyde_MonoGlcUA	3-Hydroxy-4-methoxybenzaldehyde_MonoGlcUA	Phytochemicals		reviewed	Corrupted name corrected to the user-specified display name 3-Hydroxy-4-methoxybenzaldehyde (isovanillin); original structure review retained.
Jasmonic acid_MonoGlcUA	Jasmonic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Kaempferol_MonoGlcUA	Kaempferol_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Linalool oxide_MonoGlcUA	Linalool oxide_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Maltol_MonoGlcUA	Maltol_MonoGlcUA	Phytochemicals		reviewed	Plant-associated natural product; encoded structure reviewed.
Methyl salicylate_MonoGlcUA	Methyl salicylate_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Naringenin_MonoGlcUA	Naringenin_MonoGlcUA	Phytochemicals		reviewed;multiple_aglycones	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Multiple encoded aglycones occur under the cleaned name: 2; stereospecific and unspecified forms. Existing requested name-level pooling retained, with this flag.
Quercetin_DiGlcUA	Quercetin_DiGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Quercetin_MonoGlcUA	Quercetin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Rutin_MonoGlcUA	Rutin_MonoGlcUA	Phytochemicals		reviewed	Plant-associated natural product; encoded structure reviewed.
Scopoletin_MonoGlcUA	Scopoletin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Sinapaldehyde_MonoGlcUA	Sinapaldehyde_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Sinapic acid_MonoGlcUA	Sinapic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Syringaldehyde_MonoGlcUA	Syringaldehyde_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Taxifolin_MonoGlcUA	Taxifolin_MonoGlcUA	Phytochemicals		reviewed	Plant-associated natural product; encoded structure reviewed.
Totarol_MonoGlcUA	Totarol_MonoGlcUA	Phytochemicals		reviewed	Plant-associated natural product; encoded structure reviewed.
7-Hydroxycoumarine_MonoGlcUA	Umbelliferone_MonoGlcUA	Phytochemicals		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
Vanillic acid_MonoGlcUA	Vanillic acid_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
4-Hydroxy-3-methoxybenzaldehyde_MonoGlcUA	Vanillin_MonoGlcUA	Phytochemicals		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
Wogonin_MonoGlcUA	Wogonin_MonoGlcUA	Phytochemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
4-Methoxybenzoic acid_MonoGlcUA	p-Anisic acid_MonoGlcUA	Phytochemicals		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
Anisic acid_MonoGlcUA	p-Anisic acid_MonoGlcUA	Phytochemicals		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
4 Methoxycinnamic acid predominantly trans_MonoGlcUA	trans-4-Methoxycinnamic acid_MonoGlcUA	Phytochemicals		reviewed	Trans-methoxycinnamic acid / plant-related phenylpropanoid grouping; origin of the purchased standard is not inferred.
Ferulic acid_MonoGlcUA	trans-Ferulic acid_MonoGlcUA	Phytochemicals		stereo_retained	Encoded double-bond E geometry retained; not merged with geometry-unspecified ferulic-acid entry.
trans-1,2-(3,4',5-Trihydroxydiphenyl)ethylene_MonoGlcUA	trans-Resveratrol_MonoGlcUA	Phytochemicals		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
1,(5alpha)-ANDROSTEN-17beta-OL-3-ONE_MonoGlcUA	1,(5alpha)-ANDROSTEN-17beta-OL-3-ONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
4-PREGNEN-17A,21-DIOL-3,20-DIONE_MonoGlcUA	11-Deoxycortisol_MonoGlcUA	Steroids	Other steroids	verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
4-PREGNEN-17a-21-DIOL-3,20-DIONE_MonoGlcUA	11-Deoxycortisol_MonoGlcUA	Steroids	Other steroids	verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
4-pregnen-17, 21-diol-3, 20-dione_MonoGlcUA	11-Deoxycortisol_MonoGlcUA	Steroids	Other steroids	verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
11-Ketotestosterone_MonoGlcUA	11-Ketotestosterone_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
3A, 6K_MonoGlcUA	3A, 6K_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
3K, 12K_MonoGlcUA	3K, 12K_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5 alpha-Androstane-3 alpha,17 beta-diol_MonoGlcUA	5 alpha-Androstane-3 alpha,17 beta-diol_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5-ANDROSTEN-3beta,17beta-DIOL_MonoGlcUA	5-ANDROSTEN-3beta,17beta-DIOL_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5-ANDROSTEN-3beta-OL-16-ONE_MonoGlcUA	5-ANDROSTEN-3beta-OL-16-ONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5-PREGNEN-3beta,21-DIOL-20-ONE_MonoGlcUA	5-PREGNEN-3beta,21-DIOL-20-ONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5a-PREGNAN-21-OL-3,20-DIONE_MonoGlcUA	5a-PREGNAN-21-OL-3,20-DIONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5a-pregnan-20b-ol-3-one_MonoGlcUA	5a-pregnan-20b-ol-3-one [name-SMILES review]_MonoGlcUA	Steroids	Other steroids	name_structure_conflict	Encoded aglycone has a C20 ketone side chain and a ring hydroxyl, conflicting with the name 20-ol/3-one. Mass cannot resolve positional isomers.
5alpha-ANDROSTAN-17alpha-OL-3-ONE_MonoGlcUA	5alpha-ANDROSTAN-17alpha-OL-3-ONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5alpha-ANDROSTAN-17beta-OL-3,11-DIONE_MonoGlcUA	5alpha-ANDROSTAN-17beta-OL-3,11-DIONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5alpha-ANDROSTAN-3alpha-OL-17-ONE_MonoGlcUA	5alpha-ANDROSTAN-3alpha-OL-17-ONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5alpha-ANDROSTAN-3beta,16alpha-DIOL-17-ONE_MonoGlcUA	5alpha-ANDROSTAN-3beta,16alpha-DIOL-17-ONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5alpha-Androstane-3beta,17beta-diol_MonoGlcUA	5alpha-Androstane-3beta,17beta-diol_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5alpha-PREGNAN-11alpha-OL-3,20-DIONE_MonoGlcUA	5alpha-PREGNAN-11alpha-OL-3,20-DIONE_MonoGlcUA	Steroids	Other steroids	stereo_review	Encoded aglycone has incomplete stereochemical specification; no merge with a stereospecific counterpart. Original label retained.
5alpha-PREGNAN-3beta,20alpha-DIOL_MonoGlcUA	5alpha-PREGNAN-3beta,20alpha-DIOL_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5alpha-PREGNAN-3beta,20beta-DIOL_MonoGlcUA	5alpha-PREGNAN-3beta,20beta-DIOL_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5beta-ANDROSTAN-3alpha-OL-11,17-DIONE_MonoGlcUA	5beta-ANDROSTAN-3alpha-OL-11,17-DIONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5beta-PREGNAN-20beta-OL-3-ONE_MonoGlcUA	5beta-PREGNAN-20beta-OL-3-ONE_MonoGlcUA	Steroids	Other steroids	stereo_review	Encoded aglycone has incomplete stereochemical specification; no merge with a stereospecific counterpart. Original label retained.
5beta-PREGNAN-3alpha-OL-20-ONE_MonoGlcUA	5beta-PREGNAN-3alpha-OL-20-ONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5beta-PREGNAN-3beta,20alpha-DIOL_MonoGlcUA	5beta-PREGNAN-3beta,20alpha-DIOL_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5beta-PREGNAN-3beta,20beta-DIOL_MonoGlcUA	5beta-PREGNAN-3beta,20beta-DIOL_MonoGlcUA	Steroids	Other steroids	stereo_review	Encoded aglycone has incomplete stereochemical specification; no merge with a stereospecific counterpart. Original label retained.
5beta-PREGNANE-3alpha,17alpha,20alpha-TRIOL_MonoGlcUA	5beta-PREGNANE-3alpha,17alpha,20alpha-TRIOL_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
5beta-PREGNANE-3alpha,6alpha-DIOL-20-ONE_MonoGlcUA	5beta-PREGNANE-3alpha,6alpha-DIOL-20-ONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Betamethasone_MonoGlcUA	Betamethasone_MonoGlcUA	Steroids	Other steroids	reviewed	Glucocorticoid drug; steroid placement takes precedence. Distinct stereoisomers are retained.
C23-Nor-3A,6B_MonoGlcUA	C23-Nor-3A,6B_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
CA-4AP_MonoGlcUA	CA-4AP_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Chenodeoxycholic acid_MonoGlcUA	Chenodeoxycholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
CA (Cholic acid)_MonoGlcUA	Cholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	user_confirmed_synonym_merge	User-confirmed synonym; merged before counting distinct file USIs.
Cholic acid_MonoGlcUA	Cholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	user_confirmed_synonym_merge	User-confirmed synonym; merged before counting distinct file USIs.
DCA-4AP_MonoGlcUA	DCA-4AP_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
DCA_2-aminophenol_MonoGlcUA	DCA_2-aminophenol_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
DCA_ILe_MonoGlcUA	DCA_ILe_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Dehydroisoandrosterone_MonoGlcUA	Dehydroisoandrosterone_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
DCA (Deoxycholic acid)_MonoGlcUA	Deoxycholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
Deoxycholic acid_MonoGlcUA	Deoxycholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
Dexamethasone_MonoGlcUA	Dexamethasone_MonoGlcUA	Steroids	Other steroids	reviewed	Glucocorticoid drug; steroid placement takes precedence. Distinct stereoisomers are retained.
EPIANDROSTERONE_MonoGlcUA	EPIANDROSTERONE_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Estradiol (E2)_MonoGlcUA	Estradiol_MonoGlcUA	Steroids	Other steroids	reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
ESTRIOL (1, 3, 5(10)-ESTRATRIEN-3, 16alpha, 17beta-triol)_MonoGlcUA	Estriol_MonoGlcUA	Steroids	Other steroids	verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
Estriol_MonoGlcUA	Estriol_MonoGlcUA	Steroids	Other steroids	verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
1,3,5(10)-ESTRATRIEN-3-OL-17-ONE (ESTRONE)_MonoGlcUA	Estrone_MonoGlcUA	Steroids	Other steroids	reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit.
Etiocholanediol_MonoGlcUA	Etiocholanediol_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Glycochenodeoxycholic acid_MonoGlcUA	Glycochenodeoxycholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Gly-LCA (Glycolithocholic acid)_MonoGlcUA	Glycolithocholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	user_confirmed_synonym_merge	User-confirmed synonym; merged before counting distinct file USIs.
glycolithocholic acid_MonoGlcUA	Glycolithocholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	user_confirmed_synonym_merge	User-confirmed synonym; merged before counting distinct file USIs.
Hydrocortisone_MonoGlcUA	Hydrocortisone_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Hyocholic acid_MonoGlcUA	Hyocholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Hyodeoxycholic acid_MonoGlcUA	Hyodeoxycholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Hyodeoxycholic acid_iso2_MonoGlcUA	Hyodeoxycholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	iso_index_pooled_by_request	User-requested name-level pooling: remove iso index after reviewed synonym mapping, including iso-only names. Recount distinct file USIs within each resulting compound and organ/disease; pooling does not establish chromatographic or stereochemical identity.
Lithocholyl glycine ethyl ester_MonoGlcUA	Lithocholyl glycine ethyl ester [name-SMILES review]_MonoGlcUA	Steroids	Bile acids / derivatives	name_structure_conflict	Encoded aglycone has a free glycine carboxyl group and formula C26H43NO4; ethyl ester would add C2H4 (28.031300 Da). Scan 627 m/z 610.358573 fits free acid conjugate, not named ethyl ester.
Norlithocholic acid_MonoGlcUA	Norlithocholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Nutriacholic acid_MonoGlcUA	Nutriacholic acid_MonoGlcUA	Steroids	Bile acids / derivatives	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Prednisolone_MonoGlcUA	Prednisolone_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Prednisone_MonoGlcUA	Prednisone_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
testosterone_MonoGlcUA	testosterone_MonoGlcUA	Steroids	Other steroids	reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
1-Methyl-1H-indole-4-carboxylic acid_MonoGlcUA	1-Methyl-1H-indole-4-carboxylic acid_MonoGlcUA	Tryptophan metabolites		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Broad indole-family placement as requested; metabolic origin not established.
2-Amino-3-hydroxybenzoic acid_MonoGlcUA	3-Hydroxyanthranilic acid_MonoGlcUA	Tryptophan metabolites		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
3-Hydroxyanthranilic acid hydrochloride_MonoGlcUA	3-Hydroxyanthranilic acid_MonoGlcUA	Tryptophan metabolites		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
3-Hydroxyanthranilic acid hydrochloride_iso1_MonoGlcUA	3-Hydroxyanthranilic acid_MonoGlcUA	Tryptophan metabolites		iso_index_pooled_by_request	User-requested name-level pooling: remove iso index after reviewed synonym mapping, including iso-only names. Recount distinct file USIs within each resulting compound and organ/disease; pooling does not establish chromatographic or stereochemical identity.
4-Hydroxyindole_MonoGlcUA	4-Hydroxyindole_MonoGlcUA	Tryptophan metabolites		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Broad indole-family placement as requested; metabolic origin not established.
5-Hydroxyindole_MonoGlcUA	5-Hydroxyindole_MonoGlcUA	Tryptophan metabolites		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Broad indole-family placement as requested; metabolic origin not established.
5-Methoxyindole-3-acetic acid_MonoGlcUA	5-Methoxyindole-3-acetic acid_MonoGlcUA	Tryptophan metabolites		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Broad indole-family placement as requested; metabolic origin not established.
6-Hydroxy-2-methylindole_MonoGlcUA	6-Hydroxy-2-methylindole_MonoGlcUA	Tryptophan metabolites		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Broad indole-family placement as requested; metabolic origin not established.
Anthranilic acid_MonoGlcUA	Anthranilic acid_MonoGlcUA	Tryptophan metabolites		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Indole-3-carboxylic acid_MonoGlcUA	Indole-3-carboxylic acid_MonoGlcUA	Tryptophan metabolites		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Broad indole-family placement as requested; metabolic origin not established.
3-Indolepropionic acid_MonoGlcUA	Indole-3-propionic acid_MonoGlcUA	Tryptophan metabolites		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit. Broad indole-family placement as requested; metabolic origin not established.
Indole-5-carboxylic acid_MonoGlcUA	Indole-5-carboxylic acid_MonoGlcUA	Tryptophan metabolites		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Broad indole-family placement as requested; metabolic origin not established.
Indoline_MonoGlcUA	Indoline_MonoGlcUA	Tryptophan metabolites		reviewed	Hydrogenated indole included in the user-requested broad indole-family group; not an assertion of a tryptophan pathway origin. Broad indole-family placement as requested; metabolic origin not established.
3-Indoleethanol_MonoGlcUA	Tryptophol_MonoGlcUA	Tryptophan metabolites		reviewed	Display name standardized after inspecting encoded aglycone; original name retained in this audit. Broad indole-family placement as requested; metabolic origin not established.
10-Hydroxydecanoic acid_MonoGlcUA	10-Hydroxydecanoic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
11-Hydroxyundecanoic acid_MonoGlcUA	11-Hydroxyundecanoic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
12-Hydroxydodecanoic acid_MonoGlcUA	12-Hydroxydodecanoic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
12-Hydroxystearic acid_MonoGlcUA	12-Hydroxystearic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
15-Hydroxypentadecanoic acid_MonoGlcUA	15-Hydroxypentadecanoic acid_MonoGlcUA	Fatty acids		reviewed	Hydroxylated long-chain fatty acid, verified from the encoded aglycone.
16-Hydroxyhexadecanoic acid_MonoGlcUA	16-Hydroxyhexadecanoic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
17-Hydroxyheptadecanoic acid_MonoGlcUA	17-Hydroxyheptadecanoic acid_MonoGlcUA	Fatty acids		reviewed	Hydroxylated long-chain fatty acid, verified from the encoded aglycone.
9-Hydroxynonanoic acid_MonoGlcUA	9-Hydroxynonanoic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Aleuritic acid_MonoGlcUA	Aleuritic acid_MonoGlcUA	Fatty acids		stereo_review	These two names encode identical non-stereospecified SMILES, but erythro specifies a stereochemical relationship. Kept separate pending standard/structure confirmation.
Hexadecanedioic acid_MonoGlcUA	Hexadecanedioic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Ricinoleic acid_MonoGlcUA	Ricinoleic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
Zinc ricinoleate_iso1_MonoGlcUA	Ricinoleic acid_MonoGlcUA	Fatty acids		iso_index_pooled_by_request	User-requested name-level pooling: remove iso index after reviewed synonym mapping, including iso-only names. Recount distinct file USIs within each resulting compound and organ/disease; pooling does not establish chromatographic or stereochemical identity.
Tetradecanedioic acid_MonoGlcUA	Tetradecanedioic acid_MonoGlcUA	Fatty acids		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin.
erythro Aleuritic acid_MonoGlcUA	erythro Aleuritic acid_MonoGlcUA	Fatty acids		stereo_review	These two names encode identical non-stereospecified SMILES, but erythro specifies a stereochemical relationship. Kept separate pending standard/structure confirmation.
1,10-Decanediol_MonoGlcUA	1,10-Decanediol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
1,12-Dodecanediol_MonoGlcUA	1,12-Dodecanediol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
1,7-Heptanediol_MonoGlcUA	1,7-Heptanediol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
1,8-Octanediol_MonoGlcUA	1,8-Octanediol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
1-(2-Butoxy-1-methylethoxy)propan-2-ol_MonoGlcUA	1-(2-Butoxy-1-methylethoxy)propan-2-ol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
1-Butoxy-2-propanol_MonoGlcUA	1-Butoxy-2-propanol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2,2'-Methylenediphenol_MonoGlcUA	2,2'-Methylenediphenol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2,3-Dimethylphenol_MonoGlcUA	2,3-Dimethylphenol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2,4,4'-Trihydroxybenzophenone_MonoGlcUA	2,4,4'-Trihydroxybenzophenone_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2,4-Dihydroxybenzophenone_MonoGlcUA	2,4-Dihydroxybenzophenone_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2-(Hexyloxy)ethanol_MonoGlcUA	2-(Hexyloxy)ethanol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2-Aminobenzothiazole_MonoGlcUA	2-Aminobenzothiazole_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2-Aminophenol_MonoGlcUA	2-Aminophenol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2-Ethyl-1,3-hexanediol_MonoGlcUA	2-Ethyl-1,3-hexanediol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2-Ethylhexyl salicylate_MonoGlcUA	2-Ethylhexyl salicylate_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
2-Isobutoxyethanol_MonoGlcUA	2-Isobutoxyethanol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
3,5-Di-tert-butyl-4-hydroxybenzoic acid_MonoGlcUA	3,5-Di-tert-butyl-4-hydroxybenzoic acid_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
3-Aminophenol_MonoGlcUA	3-Aminophenol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
4-Hydroxydiphenylamine_MonoGlcUA	4-Hydroxydiphenylamine_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
8-Hydroxyquinoline_MonoGlcUA	8-Hydroxyquinoline_MonoGlcUA	Environmental chemicals		reviewed	Dual-use fungicide and antiseptic; placed with environmental/biocidal chemicals by display policy. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
Basic red 2_MonoGlcUA	Basic red 2_MonoGlcUA	Environmental chemicals		adduct_review	SMILES contains a permanent +1 cation. PEPMASS 491.192511 corresponds to the encoded cation, while the label says [M+H]+; [M]+-type annotation needs review. No mass correction was applied. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
Ethyl maltol_MonoGlcUA	Ethyl maltol_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
Ethylvanillin_MonoGlcUA	Ethylvanillin_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
Fenhexamid_MonoGlcUA	Fenhexamid_MonoGlcUA	Environmental chemicals		reviewed	Fungicide / agrochemical. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
Icaridin_MonoGlcUA	Icaridin_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
Propyi gattate gattussaurepropytesto 30_MonoGlcUA	Propyl gallate_MonoGlcUA	Environmental chemicals		reviewed	Garbled supplier name restored from propyl gallate aglycone; classified with consumer additives. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
Sorbic acid_MonoGlcUA	Sorbic acid_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
Vanitrope_MonoGlcUA	Vanitrope_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
cis-3-Hexenyl salicylate_MonoGlcUA	cis-3-Hexenyl salicylate_MonoGlcUA	Environmental chemicals		reviewed	Consumer fragrance chemical; use-based grouping. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
m-Anisidine_MonoGlcUA	m-Anisidine_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
o-Anisidine_MonoGlcUA	o-Anisidine_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
o-Anisidine hydrochloride_iso1_MonoGlcUA	o-Anisidine_MonoGlcUA	Environmental chemicals		iso_index_pooled_by_request	User-requested name-level pooling: remove iso index after reviewed synonym mapping, including iso-only names. Recount distinct file USIs within each resulting compound and organ/disease; pooling does not establish chromatographic or stereochemical identity.
p-Toluic acid_MonoGlcUA	p-Toluic acid_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
p-Toluidine_MonoGlcUA	p-Toluidine_MonoGlcUA	Environmental chemicals		reviewed	Name and encoded aglycone inspected; class is an operational display grouping, not proof of biological origin. Use-based industrial/consumer/environmental category; sample exposure is not inferred.
1,2-Dimethylpropylamine_MonoGlcUA	1,2-Dimethylpropylamine_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
1-(Pyridin-2-yl)-1H-pyrazol-5-amine_MonoGlcUA	1-(Pyridin-2-yl)-1H-pyrazol-5-amine_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
1H-Indazol-7-amine_MonoGlcUA	1H-Indazol-7-amine_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
2 3 Dihydroxypyridine_MonoGlcUA	2,3-Dihydroxypyridine_MonoGlcUA	Others		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
2,3-Dihydroxypyridine_MonoGlcUA	2,3-Dihydroxypyridine_MonoGlcUA	Others		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
2,5-Dimethyl-1,3-thiazole-4-carboxylic acid_MonoGlcUA	2,5-Dimethyl-1,3-thiazole-4-carboxylic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
2-(2-Naphthyloxy)ethanol_MonoGlcUA	2-(2-Naphthyloxy)ethanol_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
2-(Ethylthio)benzoic acid_MonoGlcUA	2-(Ethylthio)benzoic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
2-Amino-4-phenylphenol_MonoGlcUA	2-Amino-4-phenylphenol_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
2-Hydroxy-1-naphthoic acid_MonoGlcUA	2-Hydroxy-1-naphthoic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
2-Hydroxyacetophenone_MonoGlcUA	2-Hydroxyacetophenone [name-SMILES review]_MonoGlcUA	Others		name_structure_conflict	Encoded aglycone is HOCH2-C(=O)-phenyl (phenacyl alcohol). Name can be confused with ring-2-hydroxyacetophenone; verify supplier identity before assigning a plant-phenolic class.
2-Methyl-3-furoic acid_MonoGlcUA	2-Methyl-3-furoic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
2-Methylcinnamic acid_MonoGlcUA	2-Methylcinnamic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
2-Vinylaniline_MonoGlcUA	2-Vinylaniline_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3 Hydroxycoumarin_MonoGlcUA	3 Hydroxycoumarin_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3,4-(Methylenedioxy)cinnamic acid_MonoGlcUA	3,4-(Methylenedioxy)cinnamic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3,4-Diaminobenzonitrile_MonoGlcUA	3,4-Diaminobenzonitrile_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3,5-Dimethyl-4-methoxybenzoic acid_MonoGlcUA	3,5-Dimethyl-4-methoxybenzoic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3-(4-Hydroxyphenyl)-1-propanol_MonoGlcUA	3-(4-Hydroxyphenyl)-1-propanol_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3-(Tertbutyl)aniline_MonoGlcUA	3-(Tertbutyl)aniline_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3-Aminocoumarin_MonoGlcUA	3-Aminocoumarin_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3-Anilino-1-propanol_MonoGlcUA	3-Anilino-1-propanol_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3-Hydroxyacetophenone_MonoGlcUA	3-Hydroxyacetophenone_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3-Hydroxybenzaldehyde_MonoGlcUA	3-Hydroxybenzaldehyde_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
3-Methyl-5-phenylpentan-1-ol_MonoGlcUA	3-Methyl-5-phenylpentan-1-ol_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4 Hydroxycoumarin_MonoGlcUA	4 Hydroxycoumarin_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4'-Aminoacetophenone_MonoGlcUA	4'-Aminoacetophenone_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4-(4-Isobutylphenyl)-1,3-thiazol-2-amine_MonoGlcUA	4-(4-Isobutylphenyl)-1,3-thiazol-2-amine_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4-(Butylamino)benzoic acid_MonoGlcUA	4-(Butylamino)benzoic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4-(Diethylamino)salicylaldehyde_MonoGlcUA	4-(Diethylamino)salicylaldehyde_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4-Butylaniline_MonoGlcUA	4-Butylaniline_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4-Hydroxybenzotriazole_MonoGlcUA	4-Hydroxybenzotriazole_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4-Methylthiophene-2-carboxylic acid_MonoGlcUA	4-Methylthiophene-2-carboxylic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4-Phenyl-1H-pyrazol-3-amine_MonoGlcUA	4-Phenyl-1H-pyrazol-3-amine_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4-tert-Butylaniline_MonoGlcUA	4-tert-Butylaniline_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
4H,5H,6H Cyclopenta [b]thiophene-2-carboxylic acid_MonoGlcUA	5,6-Dihydro-4H-cyclopenta[b]thiophene-2-carboxylic acid_MonoGlcUA	Others		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
5 6 Dihydro 4H cyclopenta B thiophene 2 carboxylic acid aldrichcpr_MonoGlcUA	5,6-Dihydro-4H-cyclopenta[b]thiophene-2-carboxylic acid_MonoGlcUA	Others		verified_synonym_merge	Verified synonym group: same neutral stereospecific aglycone and glucuronide count; union file USIs before recounting.
5-Ethyl-2-pyridine ethanol_MonoGlcUA	5-Ethyl-2-pyridine ethanol_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
5-Hydroxy-3,4-dihydro-2(1H)-quinolinone_MonoGlcUA	5-Hydroxy-3,4-dihydro-2(1H)-quinolinone_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
5-Methyl-1H-benzimidazol-2-amine_MonoGlcUA	5-Methyl-1H-benzimidazol-2-amine_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
5-Methyl-2-thiophenecarboxylic acid_MonoGlcUA	5-Methyl-2-thiophenecarboxylic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
6-Amino-2H-chromen-2-one_MonoGlcUA	6-Amino-2H-chromen-2-one_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
6-Hydroxy-3,4-dihydro-2H-isoquinolin-1-one_MonoGlcUA	6-Hydroxy-3,4-dihydro-2H-isoquinolin-1-one_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
7,8-Dihydroxy-4-methylcoumarin_MonoGlcUA	7,8-Dihydroxy-4-methylcoumarin_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
8-Amino-2-naphthol_MonoGlcUA	8-Amino-2-naphthol_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
8-Hydroxyquinaldine_MonoGlcUA	8-Hydroxyquinaldine_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
Kojic acid_MonoGlcUA	Kojic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
L(+)-Tartaric acid_MonoGlcUA	L(+)-Tartaric acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
N-Acetyltyramine_MonoGlcUA	N-Acetyltyramine_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
N-Carbobenzyloxyalanine_MonoGlcUA	N-Carbobenzyloxyalanine [name-SMILES review]_MonoGlcUA	Others		name_structure_conflict	SMILES aglycone is 3,5-dimethylbenzoic acid (C9H10O2), not N-Cbz-alanine. Scan 1974 m/z 344.133993 [M+NH4]+ fits the encoded structure; name-derived expected conjugate is about 417.150369. Source identity needs correction.
Phenazine-1-carboxylic acid_MonoGlcUA	Phenazine-1-carboxylic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
Pyridoxine hydrochloride_iso1_MonoGlcUA	Pyridoxine hydrochloride_MonoGlcUA	Others		iso_index_pooled_by_request	User-requested name-level pooling: remove iso index after reviewed synonym mapping, including iso-only names. Recount distinct file USIs within each resulting compound and organ/disease; pooling does not establish chromatographic or stereochemical identity.
Quinaldic acid_MonoGlcUA	Quinaldic acid_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
Quinoline-2,8-diol_MonoGlcUA	Quinoline-2,8-diol_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment.
Trimethylhydroquinone_MonoGlcUA	Trimethylhydroquinone_MonoGlcUA	Others		reviewed	Structure inspected; synthetic building block, other metabolite, or source/use insufficiently resolved for one of the six named classes. No name-keyword forced reassignment."""
DRUG_NAMES_RAW = ['(S)-(+)-Ketoprofen', '2-(3-Benzoylphenyl)propanic acid', 'Azilsartan', 'Carvedilol', 'Diclofenac sodium', 'Diclofenac', 'Furosemide', 'Galanthamine', 'Gemfibrozil', 'Hydroxychloroquine', 'Ketoprofen', 'Ketorolac', 'Mefenamic acid', 'Metoclopramide', 'Metoprolol', 'Naloxone', 'Nebivolol', 'Phenolphthalein', 'Propanolol', 'Propranolol', 'Quinine', 'Sulfamethoxazole', 'Telmisartan', 'Ticagrelor', 'Venlafaxine', 'Vidarabine monohydrate', 'Zidovudine']
PHYTO_NAMES_RAW = ['(+)-Catechin hydrate', '(-)-Epicatechin', '(Z)-Capsaicin', '2 Hydroxy 4 methoxyacetophenone', '2-Hydroxy-4-methoxybenzaldehyde', '2,4-Dimethoxycinnamic acid', '2-Methoxybenzoic acid', '3 4 Dihydroxybenzaldehyde', '3,4-Dimethoxybenzoic acid', '3-Hydroxy-4-methoxycinnamic acid', '4-Hydroxy-3-methoxybenzaldehyde', '4-Hydroxy-3-methoxycinnamic acid', '4-Hydroxycinnamic acid', '4-Methoxybenzoic acid', '7-Hydroxycoumarine', '7,8-Dihydroxyflavone', 'Acacetin', 'Anisic acid', 'Baicalein', 'Biochanin A', 'Capsaicin', 'Carnosic acid', 'Curcumin', 'Daidzein', 'Equol', 'Ferulic acid', 'Formononetin', 'Genistein', 'Glycyrrhetinic acid', 'Hesperetine', 'Isoeugenol', 'Isoliquiritigenin', 'Jasmonic acid', 'Kaempferol', 'Linalool oxide', 'Methyl salicylate', 'Naringenin', 'Quercetin', 'Scopoletin', 'Sinapaldehyde', 'Sinapic acid', 'Syringaldehyde', 'Vanillic acid', 'Wogonin', "trans-1,2-(3,4',5-Trihydroxydiphenyl)ethylene"]
ENVIRONMENTAL_NAMES_RAW = ['1,10-Decanediol', '1,12-Dodecanediol', '1,7-Heptanediol', '1,8-Octanediol', '1-(2-Butoxy-1-methylethoxy)propan-2-ol', '1-Butoxy-2-propanol', "2,2'-Methylenediphenol", '2,3-Dimethylphenol', "2,4,4'-Trihydroxybenzophenone", '2,4-Dihydroxybenzophenone', '2-(Hexyloxy)ethanol', '2-Aminophenol', '2-Aminobenzothiazole', '2-Ethyl-1,3-hexanediol', '2-Ethylhexyl salicylate', '2-Isobutoxyethanol', '3-Aminophenol', '3,5-Di-tert-butyl-4-hydroxybenzoic acid', '4-Hydroxydiphenylamine', 'Ethyl maltol', 'Ethylvanillin', 'Icaridin', 'm-Anisidine', 'o-Anisidine hydrochloride', 'o-Anisidine', 'p-Toluidine', 'p-Toluic acid', 'Sorbic acid', 'Vanitrope']


def check_columns(df, required, label):
    absent = set(required) - set(df.columns)
    if absent:
        raise ValueError(f"{label}: missing columns: {', '.join(sorted(absent))}")


def clean_label(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    return None if value.lower() in {"", "na", "nan", "null", "none", "missing value"} else value


def normalize_body_parts(labels):
    return labels.map(clean_label).replace({
        **dict.fromkeys(["skin of trunk", "skin of pes", "head or neck skin", "axilla skin", "skin of manus", "arm skin", "skin of leg"], "skin"),
        "blood plasma": "blood", "blood serum": "blood"})


def clean_mgf_name(value):
    if pd.isna(value):
        return None
    value = re.sub(r"\s+\[\[[^\[\]]+\]\d*[+-]\]\s*$", "", str(value))
    value = re.sub(r"\s*\(known isomers:[^;()]*;\s*isobaric peaks in run:[^()]*\)", "", value)
    return clean_label(re.sub(r"_str[23](?=_|\s|$)", "", value))


def audited_name_key(value):
    """Key for the historical dictionary only; never use as a display label."""
    if pd.isna(value):
        return None
    return re.sub(r"_(Mono|Di|Tri|Tetra)GlcA(?=\s|$)", r"_\1GlcUA", str(value))


def compound_family_label(names):
    """Use the source spelling for plot titles and output filenames."""
    families = {family for name in names if not pd.isna(name)
                for family in re.findall(r"Glc(?:U)?A", str(name))}
    return "+".join(sorted(families)) or "GlcA"


def normalize_group_name(value):
    if pd.isna(value):
        return None
    value = re.sub(r"_iso[0-9]+(?=_|\s|$)", "", str(value), flags=re.I)
    value = re.sub(r"^(Isovanillin|3\?\?ydroxy\?\?\?\?ethoxybenzaldehyde)(?=_|$)",
                   "3-Hydroxy-4-methoxybenzaldehyde", value, flags=re.I)
    value = clean_label(value)
    if value in {"CA (Cholic acid)_MonoGlcUA", "Cholic acid [CA entry; stereo review]_MonoGlcUA",
                 "Cholic acid_MonoGlcUA"}:
        return "Cholic acid_MonoGlcUA"
    if value in {"Gly-LCA (Glycolithocholic acid)_MonoGlcUA",
                 "Glycolithocholic acid [Gly-LCA; stereo review]_MonoGlcUA",
                 "Glycolithocholic acid [stereo incomplete]_MonoGlcUA",
                 "glycolithocholic acid_MonoGlcUA", "Glycolithocholic acid_MonoGlcUA"}:
        return "Glycolithocholic acid_MonoGlcUA"
    return value


DISPLAY_NAME_ALIASES = {
    "Farnesol mixture of cis trans isomers": "Farnesol",
    "Fenoprofen calcium sulfate monohydrate": "Fenoprofen",
    "Divalproex sodium": "Valproic acid",
    "Vidarabine monohydrate": "Vidarabine",
    "(+)-Catechin hydrate": "(+)-Catechin",
    "Catechin hydrate": "Catechin",
    "Pyridoxine hydrochloride": "Pyridoxine",
    "Ellagic acid dihydrate": "Ellagic acid",
    "L-ASPARTIC Acid di-tert-butyl ester HYDROCHLORIDE": "L-ASPARTIC Acid di-tert-butyl ester",
    "4-Chloro-3-methylaniline hydrochloride": "4-Chloro-3-methylaniline",
    "L-Alprenolol hydrochloride": "L-Alprenolol",
    "Benzylhydrazine monohydrochloride": "Benzylhydrazine",
    "3-Hydroxyanthranilic acid hydrochloride": "3-Hydroxyanthranilic acid",
    "Zinc ricinoleate": "Ricinoleic acid",
    "Diclofenac sodium": "Diclofenac",
    "o-Anisidine hydrochloride": "o-Anisidine",
    "(S)-(+)-?-Aminocyclohexanepropionic acid hydrate": "(S)-(+)-?-Aminocyclohexanepropionic acid",
    "3,3'-Diethylbenzidine dihydrochloride": "3,3'-Diethylbenzidine",
    "Atropine sulfate salt monohydrate": "Atropine",
    "Loperamide hydrochloride": "Loperamide",
}
def load_standardized_names(path=NAME_STANDARDIZATION_PATH):
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    check_columns(table, ["OriginalName", "CanonicalName", "Reason", "SourceURL"], "Name standardization")
    if table.OriginalName.eq("").any() or table.CanonicalName.eq("").any() or table.OriginalName.duplicated().any():
        raise ValueError("Name standardization requires unique, nonempty source names and nonempty targets.")
    return dict(zip(table.OriginalName, table.CanonicalName))


DISPLAY_NAME_ALIASES.update(load_standardized_names())
DISPLAY_NAME_LOOKUP = {}
for _source_name, _canonical_name in DISPLAY_NAME_ALIASES.items():
    _source_key = re.sub(r"\s+", " ", _source_name).casefold()
    if _source_key in DISPLAY_NAME_LOOKUP and DISPLAY_NAME_LOOKUP[_source_key] != _canonical_name:
        raise ValueError(f"Conflicting name aliases: {_source_name}")
    DISPLAY_NAME_LOOKUP[_source_key] = _canonical_name


def normalize_display_name(value):
    """Apply reviewed whole-name aliases, never strip covalent groups by substring."""
    if pd.isna(value):
        return None
    value = str(value).strip()
    suffix = re.search(r"_(?:Mono|Di|Tri|Tetra)Glc(?:U)?A$", value)
    base = value[:suffix.start()] if suffix else value
    conjugation = suffix.group() if suffix else ""
    variant = re.search(r"_str[0-9]+$", base, flags=re.I)
    variant_label = variant.group() if variant else ""
    if variant:
        base = base[:variant.start()]
    visited = set()
    while True:
        key = re.sub(r"\s+", " ", base).casefold()
        replacement = DISPLAY_NAME_LOOKUP.get(key, base)
        if replacement == base:
            return base + variant_label + conjugation
        if key in visited:
            raise ValueError(f"Cyclic compound name aliases: {value}")
        visited.add(key)
        base = replacement


def combine_review_text(values):
    """Keep distinct provenance strings when two reviewed aliases are pooled."""
    return " | ".join(dict.fromkeys(str(value) for value in values if pd.notna(value) and str(value).strip()))


def load_name_dictionary():
    table = pd.read_csv(StringIO(AUDITED_NAMES_TSV), sep="\t", dtype=str,
                        quoting=csv.QUOTE_NONE, keep_default_na=False, na_values=[""])
    if table["OriginalCompound"].duplicated().any():
        raise ValueError("Duplicate original names in the audited dictionary.")
    table["Class"] = table["Class"].replace(CLASS_NAME_ALIASES)
    table["Compound"] = table["Compound"].map(normalize_group_name).map(normalize_display_name)
    base = table.assign(BaseName=table["OriginalCompound"].map(normalize_group_name))
    base = base[["BaseName", "Compound"]].drop_duplicates()
    if base["BaseName"].duplicated().any():
        raise ValueError("Conflicting audited names after removing iso indices.")
    return table, dict(zip(table.OriginalCompound, table.Compound)), dict(zip(base.BaseName, base.Compound))


AUDITED_NAME_TABLE, AUDITED_LOOKUP, AUDITED_BASE_LOOKUP = load_name_dictionary()


@lru_cache(maxsize=8192)
def apply_audited_name(value):
    original = clean_mgf_name(value)
    lookup_key = audited_name_key(original)
    base = normalize_group_name(lookup_key)
    result = normalize_group_name(AUDITED_LOOKUP.get(lookup_key, AUDITED_BASE_LOOKUP.get(base, base)))
    if original != lookup_key and result is not None:
        result = re.sub(r"_(Mono|Di|Tri|Tetra)GlcUA(?=\s|$)", r"_\1GlcA", result)
    return normalize_display_name(result)


def apply_audited_names(values):
    return values.map(apply_audited_name) if isinstance(values, pd.Series) else [apply_audited_name(v) for v in values]


def class_name_key(value):
    value = str(value).strip().lower()
    value = re.sub("[\u2212\u2013\u2011]", "-", value)
    value = re.sub(r"_(mono|di|tri|tetra)?glc(?:u)?a$", "", value)
    value = re.sub(r"_iso[0-9]+$", "", value)
    return re.sub(r"\s+", " ", value).strip()


DRUG_NAMES = {class_name_key(v) for v in DRUG_NAMES_RAW}
PHYTO_NAMES = {class_name_key(v) for v in PHYTO_NAMES_RAW}
ENVIRONMENTAL_NAMES = {class_name_key(v) for v in ENVIRONMENTAL_NAMES_RAW}


def load_class_review(path=CLASS_REVIEW_PATH):
    """Load exact compound-to-class decisions, retaining their evidence and status."""
    review = read_tsv(path)
    required = ["Compound", "Class", "Subgroup", "ReviewStatus", "ReviewNote", "SourceURL"]
    check_columns(review, required, "Additional compound class review")
    review["Class"] = review["Class"].replace(CLASS_NAME_ALIASES)
    if review.Compound.isna().any() or review.Compound.duplicated().any():
        raise ValueError("Additional class review requires unique, nonempty Compound names.")
    if not review.Class.isin(CLASS_ORDER).all():
        raise ValueError("Additional class review contains an unknown Class.")
    if review[["ReviewStatus", "ReviewNote"]].isna().any().any():
        raise ValueError("Additional class review requires a status and rationale for each compound.")
    steroid = review.Class.eq("Steroids")
    if not review.loc[steroid, "Subgroup"].isin(STEROID_SUBGROUP_COLORS).all():
        raise ValueError("Additional steroid class reviews require a valid Subgroup.")
    review.loc[~steroid, "Subgroup"] = None
    review["ReviewedCompounds"] = review.Compound
    review["Compound"] = apply_audited_names(review.Compound)
    records = []
    for compound, group in review.groupby("Compound", sort=False):
        if group[["Class", "Subgroup"]].fillna("").drop_duplicates().shape[0] != 1:
            raise ValueError(f"Conflicting class assignments after name normalization: {compound}")
        records.append({"Compound": compound, "Class": group.Class.iloc[0], "Subgroup": group.Subgroup.iloc[0],
                        **{column: combine_review_text(group[column]) for column in
                           ["ReviewStatus", "ReviewNote", "SourceURL", "ReviewedCompounds"]}})
    return pd.DataFrame(records, columns=[*required, "ReviewedCompounds"])


def classify_compounds(compounds, output_dir, class_review_path=CLASS_REVIEW_PATH):
    compounds = list(compounds)
    records = []
    for compound in compounds:
        key = class_name_key(compound)
        bile = bool(re.search(r"cholic|cholyl|^(?:ca|dca|cdca|udca|lca|hca|hdca|gca|gdca|gcdca|gudca|glca|tca|tdca|tcdca|tudca|tlca|alloca|allolca)([ _(-]|$)|^gly-lca", key)) or key in {"3a, 6k", "3k, 12k", "c23-nor-3a,6b"}
        steroid = bile or bool(re.search(r"androst|pregn|estratrien|testosterone|estradiol|estriol|estrone|etiocholan|hydrocortisone|prednisolone|prednisone", key))
        trp = bool(re.search(r"indole|tryptophan|tryptamine|kynuren|serotonin|melatonin", key)) or key in {
            "anthranilic acid", "3-hydroxyanthranilic acid hydrochloride", "3-hydroxyanthranilic acid", "2-amino-3-hydroxybenzoic acid"}
        fatty = bool(re.search(r"hydroxy(decanoic|undecanoic|dodecanoic|stearic|hexadecanoic|nonanoic) acid", key)) or key in {
            "hexadecanedioic acid", "tetradecanedioic acid", "ricinoleic acid", "zinc ricinoleate"}
        if steroid:
            cls = "Steroids"
        elif trp:
            cls = "Tryptophan metabolites"
        elif key in DRUG_NAMES:
            cls = "Drugs"
        elif key in PHYTO_NAMES:
            cls = "Phytochemicals"
        elif fatty:
            cls = "Fatty acyls"
        elif key in ENVIRONMENTAL_NAMES:
            cls = "Environmental chemicals"
        else:
            cls = "Others"
        subgroup = "Bile acids / derivatives" if bile else ("Other steroids" if steroid else None)
        if bile:
            basis = "Bile acid/derivative name; shorthand entries checked against supplied MGF SMILES"
        elif steroid:
            basis = "Steroid name/scaffold; steroid drugs placed here"
        elif trp and "indole" in key:
            basis = "Broad indole grouping requested by user; pathway origin not asserted"
        elif trp:
            basis = "Tryptophan-pathway name / anthranilate alias"
        elif cls == "Drugs":
            basis = "Drug-name lookup; includes naturally derived drugs"
        elif cls == "Phytochemicals":
            basis = "Plant-related name lookup; includes dietary-related metabolites"
        elif fatty:
            basis = "Fatty acid/derivative name"
        elif cls == "Environmental chemicals":
            basis = "Working industrial/consumer chemical name grouping; reviewable"
        else:
            basis = "Unresolved, other metabolite or synthetic compound; review if needed"
        records.append([compound, cls, subgroup, basis, "not in audited dictionary"])
    result = pd.DataFrame(records, columns=["Compound", "Class", "Subgroup", "ClassificationBasis", "StructureReview"])
    lookup_keys = result.Compound.map(audited_name_key)
    for compound, group in AUDITED_NAME_TABLE.groupby("Compound", sort=False):
        mask = lookup_keys.eq(compound)
        if mask.any():
            result.loc[mask, ["Class", "Subgroup", "ClassificationBasis", "StructureReview"]] = [
                group.Class.iloc[0], group.Subgroup.iloc[0], " | ".join(pd.unique(group.ReviewNote)),
                "; ".join(pd.unique(group.ReviewStatus))]
    result["PreviousClass"] = result.Class
    result["ClassReviewStatus"] = np.where(result.StructureReview.eq("not in audited dictionary"),
                                          "unreviewed_name_rule", "legacy_dictionary")
    result["ClassReviewSource"] = pd.Series([None] * len(result), dtype=object)
    result["ClassReviewNames"] = pd.Series([None] * len(result), dtype=object)
    for row in load_class_review(class_review_path).itertuples(index=False):
        mask = result.Compound.eq(row.Compound)
        if mask.any():
            result.loc[mask, ["Class", "Subgroup", "ClassificationBasis", "ClassReviewStatus", "ClassReviewSource", "ClassReviewNames"]] = [
                row.Class, row.Subgroup, row.ReviewNote, row.ReviewStatus, row.SourceURL, row.ReviewedCompounds]
    override_path = Path(output_dir) / f"{compound_family_label(compounds)}_compound_class_overrides.tsv"
    if override_path.exists():
        overrides = read_tsv(override_path)
        check_columns(overrides, ["Compound", "Class", "Subgroup"], "Class overrides")
        overrides["Class"] = overrides["Class"].replace(CLASS_NAME_ALIASES)
        overrides["Compound"] = apply_audited_names(overrides.Compound)
        overrides = overrides[["Compound", "Class", "Subgroup"]].drop_duplicates()
        if overrides.Compound.duplicated().any() or overrides.Compound.isna().any() or not overrides.Class.isin(CLASS_ORDER).all():
            raise ValueError("Invalid or duplicate compound/class in class override TSV.")
        steroid = overrides.Class.eq("Steroids")
        if not overrides.loc[steroid, "Subgroup"].isin(STEROID_SUBGROUP_COLORS).all():
            raise ValueError("Steroid overrides require a valid steroid Subgroup.")
        overrides.loc[~steroid, "Subgroup"] = None
        for row in overrides.itertuples(index=False):
            result.loc[result.Compound.eq(row.Compound), ["Class", "Subgroup", "ClassificationBasis", "ClassReviewStatus", "ClassReviewSource", "ClassReviewNames"]] = [
                row.Class, row.Subgroup, "User override", "user_override", None, row.Compound]
    result["ClassRank"] = result.Class.map({name: i + 1 for i, name in enumerate(CLASS_ORDER)})
    result["SubgroupRank"] = np.where(result.Subgroup.eq("Bile acids / derivatives"), 2, 1)
    return result.sort_values(["ClassRank", "SubgroupRank", "Compound"], kind="stable").reset_index(drop=True)


def read_tsv(path, **kwargs):
    # readr treats only empty fields and NA as missing; pandas' broader default
    # would silently erase legitimate labels such as 'None'.
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=["", "NA"], **kwargs)


def write_tsv(df, output_dir, filename):
    df.to_csv(Path(output_dir) / filename, sep="\t", index=False, na_rep="NA", lineterminator="\n")


def extract_glcua(file):
    records = []
    inside = False
    current_name = current_scan = None
    with Path(file).open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if line == "BEGIN IONS":
                inside = True
                current_name = current_scan = None
            elif inside and line.startswith("NAME="):
                current_name = line[5:].strip()
            elif inside and re.match(r"^SCANS?=", line):
                current_scan = line.split("=", 1)[1].strip()
            elif inside and line == "END IONS":
                if current_name is not None and re.search(r"Glc(?:U)?A", current_name):
                    if current_scan is None or not re.fullmatch(r"[0-9]+", current_scan):
                        raise ValueError(f"Invalid GlcA/GlcUA scan number in {file}")
                    records.append((current_scan, current_name, str(file)))
                inside = False
    return pd.DataFrame(records, columns=["Scan", "MGF_NAME", "SourceMGF"])


def normalize_file_usi(value):
    if pd.isna(value) or not str(value).strip():
        return None
    parts = str(value).strip().split(":")
    if len(parts) < 3 or parts[0] != "mzspec":
        return None
    dataset = parts[1]
    filename = parts[2].replace("\\", "/").rsplit("/", 1)[-1]
    filename = re.sub(r"\.gz$", "", filename, flags=re.I)
    # R tools::file_path_sans_ext removes a final alphanumeric extension.
    filename = re.sub(r"\.[A-Za-z0-9]+$", "", filename)
    return f"{dataset}:{filename}" if dataset and filename else None


def load_filtered_matches(matches_path, mgf_files):
    """Read qualifying library hits, retaining target spectrum and normalized file USIs."""
    glcua_info = pd.concat([extract_glcua(p) for p in mgf_files], ignore_index=True)
    if glcua_info.empty:
        raise ValueError("No spectra with GlcA or GlcUA in NAME.")
    lookup = glcua_info[["Scan", "MGF_NAME"]].drop_duplicates()
    conflicts = lookup.loc[lookup.Scan.duplicated(keep=False), "Scan"].unique()
    if len(conflicts):
        raise ValueError(f"Different MGF names share a Scan number: {', '.join(conflicts[:6])}")
    chunks = []
    query_scans = set()
    matching_rows = 0
    family = compound_family_label(lookup.MGF_NAME)
    print(f"MGF files: {len(mgf_files)}; {family} scans: {len(lookup)}", flush=True)
    # Chunking changes memory use only: filters and many-to-one lookup match R.
    for chunk in read_tsv(matches_path, chunksize=100_000):
        check_columns(chunk, ["Scan", "USI", "Delta Mass", "Matching Peaks", "Cosine"], "MASST matches")
        chunk = chunk.merge(lookup, on="Scan", how="inner", validate="many_to_one", sort=False)
        matching_rows += len(chunk)
        query_scans.update(chunk.Scan)
        for col in ["Delta Mass", "Matching Peaks", "Cosine"]:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        keep = chunk["Delta Mass"].between(-0.01, 0.01) & chunk["Matching Peaks"].ge(2) & chunk.Cosine.ge(0.7)
        chunks.append(chunk.loc[keep].copy())
    if not chunks:
        raise ValueError("The MASST matches file contains no data rows.")
    matches = pd.concat(chunks, ignore_index=True)
    matches["Compound"] = "Scan_" + matches.Scan
    matches["MASST_ORIGINAL_USI"] = matches.USI
    matches["USI"] = matches.USI.map(normalize_file_usi)
    print(f"{family} scans with matches: {len(query_scans)}; matching rows: {matching_rows}; passing thresholds: {len(matches)}", flush=True)
    return matches


def load_inputs(data_dir=DATA_DIR, *, matches_path=None, metadata_path=None, mgf_dir=None, mgf_path=None):
    data_dir = Path(data_dir)
    matches_path = Path(matches_path) if matches_path else data_dir / "combined_results_matches.tsv"
    metadata_path = Path(metadata_path) if metadata_path else data_dir / "all_sampleinformation.tsv"
    if mgf_path is not None and mgf_dir is not None:
        raise ValueError("Specify either mgf_path or mgf_dir, not both.")
    mgf_dir = Path(mgf_dir) if mgf_dir else data_dir
    if mgf_path is not None:
        mgf_files = [Path(mgf_path)]
        if not mgf_files[0].is_file():
            raise FileNotFoundError(f"MGF file not found: {mgf_files[0]}")
    else:
        mgf_files = sorted((p for p in mgf_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".mgf"), key=str)
    if not mgf_files:
        raise FileNotFoundError(f"No MGF files found in {mgf_dir}")
    matches = load_filtered_matches(matches_path, mgf_files)
    if not metadata_path.exists():
        print(f"Downloading ReDU metadata to {metadata_path}", flush=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        partial = metadata_path.with_name(metadata_path.name + ".part")
        try:
            with urlopen("https://redu.gnps2.org/dump", timeout=600) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            partial.replace(metadata_path)
        finally:
            partial.unlink(missing_ok=True)
    print("Reading ReDU metadata...", flush=True)
    needed = {"USI", "REDU_ORIGINAL_USI", "NCBITaxonomy", "UBERONBodyPartName", "DOIDCommonName", "HealthStatus"}
    metadata = read_tsv(metadata_path, usecols=lambda c: c in needed)
    check_columns(metadata, ["USI", "NCBITaxonomy", "UBERONBodyPartName", "DOIDCommonName"], "ReDU metadata")
    if "REDU_ORIGINAL_USI" not in metadata:
        metadata["REDU_ORIGINAL_USI"] = metadata.USI
    metadata["USI"] = metadata.REDU_ORIGINAL_USI.map(normalize_file_usi)
    print(f"Invalid file USIs: MASST {matches.USI.isna().sum()}, ReDU {metadata.USI.isna().sum()}", flush=True)
    # pandas otherwise matches missing keys to each other, unlike na_matches='never'.
    merged = matches.dropna(subset=["USI"]).merge(metadata.dropna(subset=["USI"]), on="USI", how="inner", suffixes=(".x", ".y"), sort=False)
    if merged.empty:
        raise ValueError("No results joined to ReDU. Check the original USI formats.")
    print(f"After ReDU join: {len(merged)} rows; {merged.Scan.nunique()} query scans", flush=True)
    return merged, metadata


# ---- Vector heatmap renderer ----
# pheatmap layout: https://github.com/raivokolde/pheatmap/blob/master/R/pheatmap.r
# Emit SVG directly so cell sizes, right-closed color bins, text, and subgroup
# gaps are retained without a plotting library resizing the matrix.
GRADIENT_ANCHORS = np.array([[185, 220, 232], [67, 141, 181], [22, 63, 102]])
# colorRamp interpolates normalized RGB channels, then multiplies by 255 and
# truncates to integers. Interpolating integers directly changes a few bins.
GRADIENT_COLORS = ["#" + "".join(f"{int(v):02X}" for v in rgb) for rgb in
                   np.column_stack([255 * np.interp(np.linspace(0, 1, 100), [0, .5, 1], GRADIENT_ANCHORS[:, i] / 255) for i in range(3)])]
HEATMAP_COLORS = np.array(["#FFFFFF", *GRADIENT_COLORS])
FONT_FAMILY = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
TEXT_METRICS = TextToPath()


@lru_cache(maxsize=8192)
def text_width(text, size=9, bold=False):
    prop = FontProperties(family=FONT_FAMILY, size=size, weight="bold" if bold else "normal")
    return TEXT_METRICS.get_text_width_height_descent(str(text), prop, ismath=False)[0]


def color_indices(values, upper):
    # R cut(..., right=TRUE): zero alone is white; tiny positives are blue.
    return np.searchsorted(np.linspace(0, upper, 101), values, side="left").clip(0, 100)


class SVGCanvas:
    def __init__(self, width, height):
        self.root = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg",
            "width": f"{width:.2f}pt", "height": f"{height:.2f}pt", "viewBox": f"0 0 {width:.2f} {height:.2f}"})
        self.rect(0, 0, width, height, "#FFFFFF")

    def rect(self, x, y, width, height, fill, stroke="none"):
        ET.SubElement(self.root, "rect", {"x": f"{x:.2f}", "y": f"{y:.2f}", "width": f"{width:.2f}",
            "height": f"{height:.2f}", "fill": fill, "stroke": stroke, "stroke-width": "0.75"})

    def text(self, text, x, y, size=9, fill="#000000", bold=False, anchor="start", rotation=None):
        # y denotes the visual midline, analogous to grid.text(vjust=.5).
        baseline = y + size * .358
        attrs = {"font-size": str(size), "font-family": FONT_FAMILY, "fill": fill,
                 "text-anchor": anchor, "xml:space": "preserve"}
        if bold:
            attrs["font-weight"] = "bold"
        if rotation is None:
            attrs.update(x=f"{x:.2f}", y=f"{baseline:.2f}")
        else:
            attrs["transform"] = f"translate({x:.2f},{y:.2f}) rotate({rotation})"
            attrs["y"] = f"{size * .716:.2f}"
        ET.SubElement(self.root, "text", attrs).text = str(text)

    def save(self, path):
        ET.indent(self.root, space="  ")
        ET.ElementTree(self.root).write(path, encoding="utf-8", xml_declaration=True)


def display_label(value):
    return re.sub(r"\s*\[[^\[\]]*(?:stereo review|E/Z unspecified|stereo incomplete|name-SMILES review)[^\[\]]*\]", "", value).strip()


def save_class_heatmap(mat, title, filename, legend_title, scale_upper, class_table, output_dir,
                       cell_size=HEATMAP_CELL_SIZE, category_label="organs/diseases", *, legend_classes=None):
    if mat.empty:
        print(f"Skipping empty heatmap: {title}")
        return None
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("heatmap_cell_size must be one positive finite number.")
    rows = class_table.loc[class_table.Compound.isin(mat.columns)].copy()
    if len(rows) != len(mat.columns) or rows.Compound.duplicated().any():
        raise ValueError("Missing/duplicate compound class assignment.")
    legend_classes = list(CLASS_ORDER if legend_classes is None else legend_classes)
    if not rows.Class.isin(legend_classes).all():
        raise ValueError("Class legend does not cover every plotted compound.")
    rows["_ClassOrder"] = rows.Class.map({cls: i for i, cls in enumerate(CLASS_ORDER)})
    rows["_SubgroupOrder"] = rows.Subgroup.eq("Bile acids / derivatives").astype(int)
    rows = rows.sort_values(["_ClassOrder", "_SubgroupOrder", "Compound"], kind="stable")
    rows = rows.drop(columns=["_ClassOrder", "_SubgroupOrder"])
    # R order() uses the system collation locale; dplyr table sorting uses C.
    categories = sorted(mat.index, key=locale.strxfrm)
    mat = mat.loc[categories, rows.Compound].T
    values = mat.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Heatmap values must be finite and non-negative: {title}")
    row_labels = [display_label(v) for v in mat.index]
    rows["HeatmapRow"] = np.arange(1, len(rows) + 1)
    write_tsv(rows, output_dir, Path(filename).stem + "_row_classes.tsv")
    block = list(zip(rows.Class, rows.Subgroup.fillna("")))
    col_label_height = (max(text_width(v, 9) for v in [*categories, "Class"]) + 9 * .716) / math.sqrt(2) + 10
    # Each class has its own x-axis; subgroup boundaries only retain a small gap.
    gaps = [0] + [col_label_height + 12 if block[i][0] != block[i - 1][0] else
                  4 if block[i][1] != block[i - 1][1] else 0 for i in range(1, len(block))]
    gap_before = np.cumsum(gaps)
    nr, nc = values.shape
    class_ends = [i for i in range(nr) if i == nr - 1 or block[i][0] != block[i + 1][0]]
    matrix_width = nc * cell_size
    matrix_height = nr * cell_size + gap_before[-1]
    row_label_width = max(text_width(v, 8) for v in row_labels) + 10
    # Reserve the entire legend for this panel, even when it has few rows.
    text_height = 9 * .716
    annotation_legend_width = 2.4 * text_height + max(text_width(v, 9) for v in [*legend_classes, "Class"]) + 12
    annotation_legend_height = (1.5 + 2 * len(legend_classes)) * text_height
    plot_width = 5 + 13 + matrix_width + row_label_width + annotation_legend_width
    plot_height = 5 + max(matrix_height + col_label_height, annotation_legend_height)
    header_height = 1.65 * 72
    width = max(10 * 72, plot_width + .5 * 72, text_width(title, 19, True) + 72)
    height = header_height + plot_height + .5 * 72
    canvas = SVGCanvas(width, height)
    left = .025 * width
    canvas.text(title, left, .17 * header_height, 19, "#16324A", True)
    canvas.text(f"Y: {nr} compounds | X: {nc} {category_label} | unique file USIs", left, .38 * header_height, 10, "#526577")
    canvas.text(legend_title, left, .57 * header_height, 10, "#16324A")
    legend_width = min(.45 * width, 5 * 72)
    for i, color in enumerate(GRADIENT_COLORS):
        canvas.rect(left + i * legend_width / 100, (.72 - .075 / 2) * header_height, legend_width / 100, .075 * header_height, color)
    upper = scale_upper if np.isfinite(scale_upper) and scale_upper > 0 else 1
    ticks = np.linspace(0, upper, 5)
    # R format(signif(..., 3)) uses a common number of decimal places.
    rounded = [float(f"{tick:.3g}") for tick in ticks]
    decimals = max(len(f"{tick:.10f}".rstrip("0").partition(".")[2]) for tick in rounded)
    labels = ["0+", *[f"{tick:.{decimals}f}" for tick in rounded[1:]]]
    for tick, label in zip(ticks, labels):
        canvas.text(label, left + tick / upper * legend_width, .85 * header_height, 9, "#526577", anchor="middle")
    zero_x = left + legend_width + .035 * width
    canvas.rect(zero_x - .075 * 72, (.72 - .075 / 2) * header_height, .15 * 72, .075 * header_height, "#FFFFFF", "#AAB6C0")
    canvas.text("0 = white", zero_x + .015 * width, .72 * header_height, 9, "#526577")
    plot_x = (width - plot_width) / 2
    plot_y = header_height + 18
    matrix_x = plot_x + 18
    matrix_y = plot_y + 5
    colors = HEATMAP_COLORS[color_indices(values, upper)]
    for j in range(nc):
        for i in range(nr):
            canvas.rect(matrix_x + j * cell_size, matrix_y + i * cell_size + gap_before[i], cell_size, cell_size, colors[i, j], "#E8EEF2" if cell_size >= 3 else "none")
    for i, (label, cls) in enumerate(zip(row_labels, rows.Class)):
        y = matrix_y + i * cell_size + gap_before[i]
        canvas.rect(matrix_x - 12, y, 9, cell_size, CLASS_COLORS[cls], "#E8EEF2" if cell_size >= 3 else "none")
        canvas.text(label, matrix_x + matrix_width + 3, y + cell_size / 2, 8)
    for last_row in class_ends:
        axis_y = matrix_y + (last_row + 1) * cell_size + gap_before[last_row] + 3
        for j, label in enumerate(categories):
            canvas.text(label, matrix_x + (j + .5) * cell_size, axis_y, 9, anchor="end", rotation=-45)
        canvas.text("Class", matrix_x - 7.5, axis_y, 9, bold=True, anchor="end", rotation=-45)
    legend_x = matrix_x + matrix_width + row_label_width
    # pheatmap sizes annotation swatches at 2 * the capital-letter height.
    canvas.text("Class", legend_x, matrix_y + text_height / 2, 9, bold=True)
    for i, cls in enumerate(legend_classes):
        y = matrix_y + 1.5 * text_height + i * 2 * text_height
        canvas.rect(legend_x, y, 2 * text_height, 2 * text_height, CLASS_COLORS[cls], "#E8EEF2")
        canvas.text(cls, legend_x + 2.4 * text_height, y + text_height, 9)
    output_path = Path(output_dir) / filename
    canvas.save(output_path)
    print(f"Saved: {filename} ({nr} compounds x {nc} categories; {width / 72:.1f} x {height / 72:.1f} inches)", flush=True)
    return output_path


def save_heatmap(mat, title, filename, legend_title, class_table, output_dir,
                 cell_size=HEATMAP_CELL_SIZE, category_label="organs/diseases"):
    """Split Others from the main plot, preserving one scale and all categories."""
    if mat.empty:
        print(f"Skipping empty heatmap: {title}")
        return []
    values = mat.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Heatmap values must be finite and non-negative: {title}")
    if mat.columns.duplicated().any() or class_table.Compound.duplicated().any():
        raise ValueError(f"Missing/duplicate compound class assignment: {title}")
    lookup = class_table.set_index("Compound")
    if not mat.columns.isin(lookup.index).all() or not lookup.loc[mat.columns, "Class"].isin(CLASS_ORDER).all():
        raise ValueError(f"Invalid compound class assignment: {title}")
    upper = float(values.max())
    if upper <= 0:
        upper = 1
    others = lookup.loc[mat.columns, "Class"].eq("Others").to_numpy()
    other_filename = Path(filename).with_name(Path(filename).stem + "_Others" + Path(filename).suffix)
    panels = [
        (mat.loc[:, ~others], title, filename, [cls for cls in CLASS_ORDER if cls != "Others"]),
        (mat.loc[:, others], f"{title} - Others", other_filename, ["Others"]),
    ]
    paths = []
    for panel, panel_title, panel_filename, legend_classes in panels:
        if panel.empty:
            continue
        paths.append(save_class_heatmap(panel, panel_title, panel_filename, legend_title, upper,
                                       class_table, output_dir, cell_size, category_label,
                                       legend_classes=legend_classes))
    return paths


def taxon_counts(df, count_name):
    # pandas omits partition columns when every value is missing (or empty).
    taxon = df.NCBITaxonomy.astype("string").str.partition("|").reindex(columns=[0, 1, 2])
    tax_id = taxon[0].str.strip()
    names = taxon[2].map(clean_label).replace({"Mus": "Mus musculus"})
    valid = df.USI.notna() & taxon[1].eq("|") & tax_id.str.fullmatch(r"[0-9]+", na=False) & names.notna()
    records = pd.DataFrame({"USI": df.USI, "tax_name": names}).loc[valid].drop_duplicates()
    return records.groupby("tax_name", sort=True).size().reset_index(name=count_name)


def save_taxonomy_plot(counts, output_dir, family="GlcA"):
    if counts.empty:
        print("No usable taxonomy metadata: skipping taxonomy plot.")
        return None
    data = counts.head(20).sort_values(["count.x", "tax_name"], kind="stable")
    with mpl.rc_context({"font.family": FONT_FAMILY, "font.size": 14, "svg.fonttype": "none"}):
        fig = Figure(figsize=(10, 6))
        ax = fig.subplots()
        ax.barh(data.tax_name, data["count.x"], color="#9467BD", height=.9)
        ax.set(xlabel="Unique matched spectra", ylabel="Taxon")
        ax.set_title(f"{family} queries: top 20 taxa", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        fig.tight_layout()
        path = Path(output_dir) / f"{family}_top20_taxa.svg"
        fig.savefig(path, format="svg", facecolor="white")
    return path


def organ_counts(df):
    cols = ["Compound", "UBERONBodyPartName", "USI"]
    return (df.dropna(subset=cols)[cols].drop_duplicates()
            .groupby(["UBERONBodyPartName", "Compound"], sort=True).size().reset_index(name="UniqueMatchedFiles"))


def count_matrix(counts, category, value):
    # pivot_wider keeps compounds in first-appearance order.
    compounds = counts.Compound.drop_duplicates()
    return counts.pivot(index=category, columns="Compound", values=value).reindex(columns=compounds).fillna(0).sort_index()


def run_analysis(ReDU_MASST, redu_metadata, output_dir=OUTPUT_DIR, cell_size=HEATMAP_CELL_SIZE):
    """R RESTART HERE: input USIs must already be dataset:file normalized."""
    check_columns(ReDU_MASST, ["USI", "Scan", "MGF_NAME", "NCBITaxonomy", "UBERONBodyPartName", "DOIDCommonName"], "ReDU_MASST")
    check_columns(redu_metadata, ["USI", "NCBITaxonomy", "DOIDCommonName"], "redu_metadata")
    if ReDU_MASST.empty:
        raise ValueError("ReDU_MASST has no rows. Check the upstream join.")
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("heatmap_cell_size must be one positive finite number.")
    # Mirror base-R ordering of heatmap category labels on this system.
    previous_locale = locale.setlocale(locale.LC_COLLATE)
    try:
        locale.setlocale(locale.LC_COLLATE, "")
        return _run_analysis(ReDU_MASST, redu_metadata, Path(output_dir), cell_size)
    finally:
        locale.setlocale(locale.LC_COLLATE, previous_locale)


def _run_analysis(ReDU_MASST, redu_metadata, output_dir, cell_size):
    output_dir.mkdir(parents=True, exist_ok=True)
    matched = ReDU_MASST.copy()
    metadata = redu_metadata.copy()
    family = compound_family_label(matched.MGF_NAME.unique())
    for df in (matched, metadata):
        for col in ["USI", "NCBITaxonomy", "DOIDCommonName"]:
            df[col] = df[col].map(clean_label)
        df["DOIDCommonName"] = df.DOIDCommonName.str.lower()
    matched["QueryID"] = "Scan_" + matched.Scan.astype(str)
    matched["OriginalCompound"] = matched.MGF_NAME.map(clean_mgf_name)
    matched["Compound"] = apply_audited_names(matched.MGF_NAME)
    matched["UBERONBodyPartName"] = normalize_body_parts(matched.UBERONBodyPartName)
    if "HealthStatus" in matched:
        matched["HealthStatus"] = matched.HealthStatus.map(clean_label).str.lower()
    review_names = matched[["OriginalCompound", "Compound"]].drop_duplicates()
    review_names["AuditKey"] = review_names.OriginalCompound.map(audited_name_key)
    applied = review_names.merge(AUDITED_NAME_TABLE.drop(columns="Compound").rename(
        columns={"OriginalCompound": "AuditKey"}), on="AuditKey", how="inner")
    applied = applied[AUDITED_NAME_TABLE.columns]
    write_tsv(applied, output_dir, f"{family}_applied_name_structure_review.tsv")
    unreviewed = review_names.loc[~review_names.AuditKey.isin(AUDITED_NAME_TABLE.OriginalCompound), ["OriginalCompound"]]
    write_tsv(unreviewed, output_dir, f"{family}_names_not_in_structure_review.tsv")
    if len(unreviewed):
        warnings.warn(f"{len(unreviewed)} names were not individually structure-reviewed; iso tags were removed and available base-name aliases applied. See the unreviewed-name TSV.", stacklevel=2)
    print(f"Name review: {matched.OriginalCompound.nunique()} original names -> {matched.Compound.nunique()} displayed compound groups.", flush=True)
    taxa = taxon_counts(matched, "count.x").merge(taxon_counts(metadata, "count.y"), on="tax_name", how="left", sort=False)
    taxa["percentage"] = np.where(taxa["count.y"].gt(0), 100 * taxa["count.x"] / taxa["count.y"], np.nan)
    taxa = taxa.sort_values("count.x", ascending=False, kind="stable")
    write_tsv(taxa, output_dir, f"{family}_taxa_counts.tsv")
    paths = []
    taxonomy_path = save_taxonomy_plot(taxa, output_dir, family)
    if taxonomy_path:
        paths.append(taxonomy_path)
    mapping = matched[["Compound", "OriginalCompound", "Scan", "QueryID", "MGF_NAME"]].drop_duplicates()
    if mapping.Compound.isna().any():
        raise ValueError("Missing cleaned MGF NAME for a query scan.")
    if mapping[["Scan", "Compound"]].drop_duplicates().Scan.duplicated().any():
        raise ValueError("A scan maps to multiple cleaned names.")
    write_tsv(mapping, output_dir, f"{family}_heatmap_scan_name_mapping.tsv")
    name_counts = (matched.dropna(subset=["USI", "Compound"])[["Compound", "USI"]].drop_duplicates()
                   .groupby("Compound", sort=True).size().reset_index(name="UniqueMatchedFiles"))
    write_tsv(name_counts, output_dir, f"{family}_name_unique_file_counts.tsv")
    classes = classify_compounds(mapping.Compound.unique(), output_dir)
    write_tsv(classes, output_dir, f"{family}_compound_class_assignments.tsv")
    reviewed = classes.loc[~classes.ClassReviewStatus.isin(["legacy_dictionary", "unreviewed_name_rule"])]
    write_tsv(reviewed, output_dir, f"{family}_additional_class_review_applied.tsv")
    print(f"Additional class review: {len(reviewed)} compounds; "
          f"{classes.Class.ne(classes.PreviousClass).sum()} class changes.", flush=True)
    overall_matrix = name_counts.set_index("Compound")[["UniqueMatchedFiles"]].T
    overall_matrix.index = ["All ReDU-linked files"]
    paths.extend(save_heatmap(np.log2(1 + overall_matrix), f"{family} matches: overall file counts",
        f"{family}_overall_file_counts.svg", "log2(1 + unique matched files)", classes, output_dir,
        cell_size, category_label="summary column"))
    humans = matched.loc[matched.NCBITaxonomy.eq(HUMAN_TAXON)]
    rodents = matched.loc[matched.NCBITaxonomy.isin(RODENT_TAXA)]
    matrices = {}
    organ_tables = {}
    for group_name, data in [("humans", humans), ("rodents", rodents)]:
        counts = organ_counts(data)
        organ_tables[group_name] = counts
        write_tsv(counts, output_dir, f"{family}_organ_counts_{group_name}.tsv")
        matrices[group_name] = None
        if counts.empty:
            print(f"No usable organ metadata for {group_name}: skipping heatmap.")
            continue
        matrix = count_matrix(counts, "UBERONBodyPartName", "UniqueMatchedFiles").astype(int)
        matrices[group_name] = matrix
        paths.extend(save_heatmap(np.log2(1 + matrix), f"{family} matches in {group_name}",
            f"{family}_organ_distribution_{group_name}.svg", "log2(1 + unique matched files)", classes, output_dir, cell_size))
    denominators = (metadata.loc[metadata.NCBITaxonomy.eq(HUMAN_TAXON)].dropna(subset=["DOIDCommonName", "USI"])
                    [["DOIDCommonName", "USI"]].drop_duplicates().groupby("DOIDCommonName", sort=True).size().reset_index(name="ReDUUniqueFiles"))
    diseases = (humans.dropna(subset=["DOIDCommonName", "Compound", "USI"])[["Compound", "DOIDCommonName", "USI"]]
                .drop_duplicates().groupby(["Compound", "DOIDCommonName"], sort=True).size().reset_index(name="UniqueMatchedFiles")
                .merge(denominators, on="DOIDCommonName", how="left", sort=False))
    bad = diseases.ReDUUniqueFiles.isna() | diseases.ReDUUniqueFiles.le(0)
    if bad.any():
        warnings.warn(f"{bad.sum()} disease/query rows lack a valid denominator and were excluded.", stacklevel=2)
    diseases = diseases.loc[~bad].copy()
    diseases["Rate"] = diseases.UniqueMatchedFiles / diseases.ReDUUniqueFiles
    diseases["TotalRate"] = diseases.groupby("Compound").Rate.transform("sum")
    diseases = diseases.loc[np.isfinite(diseases.TotalRate) & diseases.TotalRate.gt(0)].copy()
    diseases["RelativePercentage"] = 100 * diseases.Rate / diseases.TotalRate
    write_tsv(diseases, output_dir, f"{family}_human_disease_distribution.tsv")
    disease_matrix = None
    if len(diseases):
        disease_matrix = count_matrix(diseases, "DOIDCommonName", "RelativePercentage")
        paths.extend(save_heatmap(disease_matrix, f"{family} matches: human disease distribution", f"{family}_diseases_humans.svg",
            "Relative normalized share (%) per cleaned name", classes, output_dir, cell_size))
    else:
        print("No usable human disease metadata: skipping disease heatmap.")
    print(f"\nOutput folder: {output_dir.resolve()}\nRows after {family} filtering and ReDU join: {len(matched)}\n"
          f"Human matching rows: {len(humans)}; rodent matching rows: {len(rodents)}\n"
          "Each heatmap separates Others into its own SVG; the pair shares one color scale.\n"
          "Counts deduplicate file USIs within each name and organ/disease.", flush=True)
    return {"ReDU_MASST_standardize": matched, "redu_standardize": metadata, "taxa_counts": taxa,
            "compound_class_table": classes, "heatmap_label_table": mapping, "name_file_counts": name_counts,
             "overall_file_counts": overall_matrix,
            "organ_counts": organ_tables, "humans_molecules_counts_by_bodypart": matrices["humans"],
            "rodents_molecules_counts_by_bodypart": matrices["rodents"], "disease_normalized": diseases,
            "disease_matrix": disease_matrix, "saved_paths": paths}


def _in_notebook():
    """True inside a Jupyter kernel (including VS Code notebooks / Interactive Window)."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


PREVIEW_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; background: #F4F6F8; color: #16324A; }}
nav a {{ margin-right: 14px; }}
h2 {{ margin-top: 36px; border-bottom: 2px solid #16324A; }}
figure {{ background: #FFFFFF; border: 1px solid #D5DDE3; margin: 0 0 24px; padding: 12px; overflow-x: auto; }}
figcaption {{ font-size: 13px; color: #526577; margin-bottom: 8px; }}
img {{ display: block; max-width: 100%; height: auto; }}
body.actual img {{ max-width: none; }}
</style></head><body>
<h1>{title}</h1>
<p>{folder} &nbsp;|&nbsp; <label><input type="checkbox" id="fit" checked> Fit figures to window width</label>
&nbsp;|&nbsp; Click a figure to open it alone at full size.</p>
<nav>{nav}</nav>
{sections}
<script>
document.getElementById("fit").onchange = e => document.body.classList.toggle("actual", !e.target.checked);
</script>
</body></html>
"""


def preview_figures(paths_by_group, output_dir=OUTPUT_DIR, open_browser=True, title="GlcA figure preview"):

    if not isinstance(paths_by_group, dict):
        paths_by_group = {"Figures": paths_by_group}
    groups = {str(name): [Path(p).resolve() for p in paths if p is not None and Path(p).exists()]
              for name, paths in paths_by_group.items()}
    groups = {name: paths for name, paths in groups.items() if paths}
    if not groups:
        print("No saved figures to preview.")
        return None
    if _in_notebook():
        from IPython.display import HTML, SVG, display
        for name, paths in groups.items():
            display(HTML(f"<h3>{html.escape(name)}</h3>"))
            for path in paths:
                display(HTML(f"<p><b>{html.escape(path.name)}</b></p>"))
                display(SVG(filename=str(path)))
        return None
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    nav, sections = [], []
    for k, (name, paths) in enumerate(groups.items()):
        anchor = f"group{k}"
        nav.append(f'<a href="#{anchor}">{html.escape(name)} ({len(paths)})</a>')
        figures = []
        for path in paths:
            # The mtime query makes the browser reload figures overwritten by a re-run.
            src = html.escape(f"{path.as_uri()}?v={path.stat().st_mtime_ns}")
            figures.append(f'<figure><figcaption>{html.escape(path.name)}</figcaption>'
                           f'<a href="{src}" target="_blank"><img src="{src}" alt="{html.escape(path.name)}"></a></figure>')
        sections.append(f'<h2 id="{anchor}">{html.escape(name)}</h2>\n' + "\n".join(figures))
    preview_path = output_dir / "figure_preview.html"
    preview_path.write_text(PREVIEW_PAGE.format(title=html.escape(title), folder=html.escape(str(output_dir)),
                                                nav="".join(nav), sections="\n".join(sections)), encoding="utf-8")
    print(f"Preview: {preview_path}", flush=True)
    if open_browser:
        webbrowser.open(preview_path.as_uri())
    return preview_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["both", "pos", "neg"], default="both",
                        help="Analyze Pos and Neg separately (default: both)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Parent directory for Pos/Neg results")
    parser.add_argument("--matches", type=Path, help="Override the matches TSV for --mode pos or neg")
    parser.add_argument("--metadata", type=Path, help="Override all_sampleinformation.tsv")
    mgf_options = parser.add_mutually_exclusive_group()
    mgf_options.add_argument("--mgf", type=Path, help="Use this single MGF for --mode pos or neg")
    mgf_options.add_argument("--mgf-dir", type=Path, help="Search this mode's directory recursively for MGF files")
    parser.add_argument("--cell-size", type=float, default=HEATMAP_CELL_SIZE, help="Square cell size in points (default: 12)")
    preview_options = parser.add_mutually_exclusive_group()
    preview_options.add_argument("--no-preview", action="store_true", help="Do not show the figures after saving")
    preview_options.add_argument("--preview-only", action="store_true",
                                 help="Preview the SVGs already in --output-dir without re-running the analysis")
    args = parser.parse_args(argv)
    if not math.isfinite(args.cell_size) or args.cell_size <= 0:
        parser.error("--cell-size must be one positive finite number")
    if args.mode == "both" and any((args.matches, args.mgf, args.mgf_dir)):
        parser.error("Input overrides require --mode pos or --mode neg, to keep the libraries separate.")
    modes = ("pos", "neg") if args.mode == "both" else (args.mode,)
    if args.preview_only:
        preview_figures({mode.upper(): sorted((args.output_dir / mode.capitalize()).glob("*.svg")) for mode in modes},
                        args.output_dir)
        return {}
    results_by_mode = {}
    for mode in modes:
        matches_name, mgf_name = MODE_INPUTS[mode]
        matches_path = args.matches if args.matches is not None else args.data_dir / matches_name
        mgf_path = None if args.mgf_dir is not None else (args.mgf if args.mgf is not None else args.data_dir / mgf_name)
        output_dir = args.output_dir / mode.capitalize()
        print(f"\n{mode.upper()} analysis\nMatches: {matches_path}\nMGF: {mgf_path or args.mgf_dir}", flush=True)
        matched, metadata = load_inputs(args.data_dir, matches_path=matches_path, metadata_path=args.metadata,
                                       mgf_path=mgf_path, mgf_dir=args.mgf_dir)
        results_by_mode[mode] = run_analysis(matched, metadata, output_dir, args.cell_size)
    if not args.no_preview:
        preview_figures({mode.upper(): results["saved_paths"] for mode, results in results_by_mode.items()},
                        args.output_dir)
    return results_by_mode


if __name__ == "__main__":
    results = main()
