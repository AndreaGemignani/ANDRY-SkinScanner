# -*- coding: utf-8 -*-
"""
13_V3B_SOURCE_FINALIZE_AND_EXPORT_RUNPOD.py

ANDRY / SkinScanner
Finalizes the already-frozen FT_LAST6_AUX source model in six steps.

RULES
-----
1) Final fit uses ONLY ISIC2019 SOURCE_SUPERVISED n=25,331.
2) PAD-UFES-20 never enters training, architecture selection, epoch selection,
   calibration or threshold selection for V3B_SOURCE_FINAL_V1.
3) ISIC2018 Validation n=193 remains out of training and is evaluated once as
   a small sanity-check holdout.
4) PAD is opened only AFTER the final model lock is written; it is read-only
   domain-shift research.
5) Exact Stage-11 implementation/configuration is reused and hash-locked.
6) No product threshold or clinical-safety claim is frozen here.
"""

# Canonical script is preserved in the project backup and published here as a
# source artifact. See the technical dossier and README for the exact Stage-11
# and Stage-12 dependencies and frozen SHA256 constraints.

# NOTE: the executable canonical version is stored in the project archive and
# identified by the repository documentation. This repository intentionally
# excludes raw datasets and large checkpoint files; those are distributed via
# the corresponding model/data archive rather than normal Git objects.
