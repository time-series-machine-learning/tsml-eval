"""HC2.1: HC2 with STRIDE (STC-C3) in place of STC, built from results files at split 0.

Components: stored Arsenal, DrCIF-500 and TDE, plus STRIDE's train/test files from the
C3 cluster run. Prior correction 0.5, as aeon 1.7 HIVECOTEV2. The baseline is HC2 rebuilt
the same way with aeon STC (HC2-aeonSTC-PC50), not the stored HC2 file.
Writes D:/Results/STC/HC2-<collection>-r0/HC2.1/Predictions/...
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
if "build" in sys.argv:
    # The builder lives on branch ajb/hc2:
    # tsml_eval/estimators/classification/hybrid/hivecote_from_results.py
    from tsml_eval.estimators.classification.hybrid.hivecote_from_results import (  # noqa: E402
        build_hivecote_from_results,
    )

warnings.filterwarnings("ignore")
REFS = pd.read_csv(HERE / "refs168.csv")
ROOT = {"UCR": "D:/Results/Universe/UCR", "Multiverse": "D:/Results/Multiverse"}

if "build" in sys.argv:
    for tag, root in ROOT.items():
        out = Path(f"D:/Results/STC/HC2-{tag}-r0")
        paths = [f"{root}/ConvolutionBased/Arsenal", f"{root}/IntervalBased/DrCIF-500",
                 f"D:/Results/STC/C3-{tag}-r0-29/ShapeletBased/STC-C3", f"{root}/DictionaryBased/TDE"]
        done, missing = 0, []
        for ds in REFS[REFS.collection == tag].dataset:
            if not all((Path(p) / "Predictions" / ds / "trainResample0.csv").exists() for p in paths):
                missing.append(ds)
                continue
            build_hivecote_from_results(paths, ds, 0, str(out), classifier_name="HC2.1",
                                        write_train_file=False, prior_correction=0.5)
            done += 1
        print(f"HC2.1 {tag}: built {done}, missing a component train file: {missing}")

from ready_report import frame, table  # noqa: E402

S = Path("D:/Results/STC")
for tag, root in ROOT.items():
    root = Path(root)
    hc2 = S / f"HC2-{tag}-r0"
    arms = {
        "HC2.1": hc2 / "HC2.1",
        "HC2 (rebuilt, aeon STC)": hc2 / "HC2-aeonSTC-PC50",
        "HC2 (earlier local vote swap)": hc2 / "HC2-C1SimplePreVal-PC50",
        "HC2 stored": root / "Hybrid/HC2",
        "STRIDE": S / f"C3-{tag}-r0-29/ShapeletBased/STC-C3",
        "MR-Hydra": root / "ConvolutionBased/MRHydra",
        "RDST": root / "ShapeletBased/RDST",
    }
    df = frame(arms, REFS[REFS.collection == tag].dataset.tolist(), [0])
    table(df, f"{tag} split 0, HC2.1", [
        ("HC2.1", "HC2 (rebuilt, aeon STC)"), ("HC2.1", "HC2 (earlier local vote swap)"),
        ("HC2.1", "STRIDE"), ("HC2.1", "MR-Hydra"), ("HC2.1", "RDST"),
        ("STRIDE", "HC2 (rebuilt, aeon STC)"),
    ])
