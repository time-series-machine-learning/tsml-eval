"""Get classifier function."""

__maintainer__ = ["TonyBagnall", "MatthewMiddlehurst"]

import re

from tsml_eval.utils.functions import str_in_nested_list

convolution_based_classifiers = [
    ["rocketclassifier", "rocket"],
    "rocket-unequal",
    ["minirocket", "mini-rocket", "minirocketclassifier"],
    ["multirocket", "multi-rocket", "multirocketclassifier"],
    ["arsenalclassifier", "arsenal"],
    "arsenal-unequal",
    ["miniarsenal", "mini-arsenal"],
    ["multiarsenal", "multi-arsenal"],
    ["hydraclassifier", "hydra"],
    ["multirockethydraclassifier", "multirockethydra", "multirocket-hydra", "mrhydra"],
    ["kgmtpclassifier", "kgmtp"],
]
deep_learning_classifiers = [
    ["timecnnclassifier", "timecnn", "cnnclassifier", "cnn"],
    ["fcnclassifier", "fcnn"],
    ["mlpclassifier", "mlp"],
    ["encoderclassifier", "encoder"],
    ["resnetclassifier", "resnet"],
    ["individualinceptionclassifier", "singleinception"],
    ["inceptiontimeclassifier", "inceptiontime", "it"],
    ["h-inceptiontimeclassifier", "h-inceptiontime"],
    ["litetimeclassifier", "litetime"],
    "litetime-mv",
    ["individualliteclassifier", "individuallite"],
    ["disjointcnnclassifier", "disjointcnn"],
]
# tsml-eval names for aeon-neuro's MOABBPipelineClassifier pipelines, named after
# MOABB's pipeline files (aeon_neuro...experimental.MOABB_PIPELINES)
moabb_pipelines = {
    "mdm-moabb": "MDM",
    "fgmdm-moabb": "FgMDM",
    "tssvm-moabb": "TSSVM",
    "tsen-moabb": "TSEN",
    "csp-lda-moabb": "CSP_LDA",
    "csp-svm-moabb": "CSP_SVM",
    "dlcsp-shlda-moabb": "DLCSPauto_shLDA",
    "trcsp-lda-moabb": "TRCSP_LDA",
    "fbcsp-svm-moabb": "FBCSP_SVM",
    "logvar-lda-moabb": "LogVar_LDA",
    "logvar-svm-moabb": "LogVar_SVM",
    "aug-tang-svm-moabb": "AUG_TANG_SVM",
    "xdawncov-mdm-moabb": "XdawnCov_MDM",
    "xdawncov-ts-svm-moabb": "XdawnCov_TS_SVM",
    "erpcov-mdm-moabb": "ERPCov_MDM",
    "xdawn-lda-moabb": "xDAWN_LDA",
}
# braindecode models trained with NeuralBench's recipe (NeuralBenchDeepClassifier),
# not aeon-neuro's own classifiers of the same models
neuralbench_deep_models = {
    "eegnet-nb": "EEGNet",
    "deep4net-nb": "Deep4Net",
    "eegconformer-nb": "EEGConformer",
    "shallowfbcspnet-nb": "ShallowFBCSPNet",
    # the rest of aeon-neuro's SUPPORTED_MODELS (_braindecode.py), the same recipe;
    # DGCNN and EEGSym are left out as they need channel_names
    "eeginceptionmi-nb": "EEGInceptionMI",
    "eegitnet-nb": "EEGITNet",
    "eegnex-nb": "EEGNeX",
    "eegsimpleconv-nb": "EEGSimpleConv",
    "eegtcnet-nb": "EEGTCNet",
    "sccnet-nb": "SCCNet",
    "tidnet-nb": "TIDNet",
    "sincshallownet-nb": "SincShallowNet",
    "fbcnet-nb": "FBCNet",
    "fbmsnet-nb": "FBMSNet",
    "fblightconvnet-nb": "FBLightConvNet",
    "ifnet-nb": "IFNet",
    "atcnet-nb": "ATCNet",
    "msvtnet-nb": "MSVTNet",
    "attentionbasenet-nb": "AttentionBaseNet",
    "sstdpn-nb": "SSTDPN",
    "mscformer-nb": "MSCFormer",
    "tmsanet-nb": "TMSANet",
    "tcformer-nb": "TCFormer",
    "gcnsnet-nb": "GCNsNet",
    "eeginceptionerp-nb": "EEGInceptionERP",
    "tsception-nb": "TSception",
    "eegminer-nb": "EEGMiner",
    "syncnet-nb": "SyncNet",
    "bdtcn-nb": "BDTCN",
    "sparcnet-nb": "SPARCNet",
    "brainmodule-nb": "BrainModule",
    "sleepstagerchambon2018-nb": "SleepStagerChambon2018",
    "contrawr-nb": "ContraWR",
}
neuro_classifiers = [
    ["eegnetclassifier", "eegnet"],
    ["deepconvnetclassifier", "deepconvnet", "dcn"],
    ["eegconformerclassifier", "eegconformer"],
    ["cbramodclassifier", "cbramod"],
    ["labramclassifier", "labram"],
    ["riemannianmdmclassifier", "riemannianmdm", "r-mdm"],
    ["riemannianknnclassifier", "riemannianknn", "r-knn"],
    ["riemannianmdm-oas", "r-mdm-oas"],
    ["riemannianknn-oas", "r-knn-oas"],
    ["riemannianmdm-lwf", "r-mdm-lwf"],
    ["riemannianknn-lwf", "r-knn-lwf"],
    ["cspclassifier", "csp", "csplda"],
    ["csprandomforestclassifier", "csprandomforest", "csprf"],
    ["cspsvmclassifier", "cspsvm", "csp-svm"],
    "csp+lda",
    "csp+svm",
    ["xdawnclassifier", "xdawn", "xdawnlda"],
    ["neuralbenchtslrclassifier", "tslr-nb"],
    ["neuralbenchxdawntslrclassifier", "xdawntslr-nb"],
    ["neuralbenchcospectralrclassifier", "cospectralr-nb"],
    "tslr-nb-gcv",
    "xdawntslr-nb-gcv",
    "cospectralr-nb-gcv",
    ["moabbtslrclassifier", "tslr-moabb"],
    ["neuralbenchctnetclassifier", "ctnet-nb"],
    # fine-tuned foundation models and their random-weight controls
    "cbramod-ft",
    "cbramod-ft-random",
    "cbramod-ft-enc",
    "cbramod-ft-enc-random",
    "cbramod-lp",
    "labram-lp",
    "labram-lp-mid16",
    "reve-lp",
    "luna-lp",
    "labram-ft",
    "labram-ft-random",
    "labram-ft-mid16",
    "reve-ft",
    "reve-ft-random",
    "luna-ft",
    "luna-ft-random",
    "eegpt-ft",
    "eegpt-ft-random",
    "biot-ft",
    "biot-ft-random",
    # standard EEG baselines: differential entropy (emotion/cognitive state) and
    # TRCA/template CCA (visual evoked potentials; run them band-passed, e.g.
    # TRCA-BP640, as slow drift swamps the raw signal)
    ["differentialentropyclassifier", "de-lr"],
    "de-svm",
    ["trcaclassifier", "trca"],
    # filter-bank TRCA (Nakanishi et al. 2018, 5 sub-bands); needs sfreq, filters
    # itself so no -BP suffix
    "fbtrca",
    # TRACE: Riemannian interval ensemble (aeon-neuro PR #296)
    ["trace", "traceclassifier"],
    ["templateccaclassifier", "templatecca"],
    *neuralbench_deep_models,
    *moabb_pipelines,
]
dictionary_based_classifiers = [
    ["bossensemble", "boss"],
    "individualboss",
    ["contractableboss", "cboss"],
    ["temporaldictionaryensemble", "tde"],
    "tde-unequal",
    "individualtde",
    "weasel",
    "weasel-logistic",
    "muse",
    "muse-logistic",
    ["weasel_v2", "weaseldilation", "weasel-dilation", "weasel-d"],
    "redcomets",
    "redcomets-500",
    ["mrseqlclassifier", "mrseql"],
    ["mrsqmclassifier", "mrsqm"],
]
distance_based_classifiers = [
    ["kneighborstimeseriesclassifier", "dtw", "1nn-dtw"],
    ["ed", "1nn-euclidean", "1nn-ed"],
    ["msm", "1nn-msm"],
    ["twe", "1nn-twe"],
    "1nn-dtw-cv",
    ["elasticensemble", "ee"],
    ["grailclassifier", "grail"],
    ["proximitytree", "proximitytreeclassifier"],
    ["proximityforest", "pf"],
    ["proximityforest2", "pf2"],
]
feature_based_classifiers = [
    "summary-500",
    ["summaryclassifier", "summary"],
    "catch22-500",
    ["catch22classifier", "catch22"],
    "catch22-outlier",
    ["freshprinceclassifier", "freshprince"],
    "freshprince-unequal",
    "freshprince-500",
    "tsfresh-nofs",
    ["tsfreshclassifier", "tsfresh"],
    ["signatureclassifier", "signatures"],
    ["tdmvdcclassifier", "tdmvdc"],
]
hybrid_classifiers = [
    ["hivecotev1", "hc1"],
    ["hivecotev2", "hc2"],
    ["hivecotev2notde", "hc2-notde-500-pc"],
    ["ristclassifier", "rist", "rist-extrat"],
    "rist-aeon",
    # GEAR channel and length reduction, then one HC2 component with its native
    # train estimate; bandpower- puts aeon-neuro BandPowerSeries first (needs sfreq)
    "gear-arsenal",
    "gear-drcif-500",
    "gear-stc-aeon",
    "bandpower-gear-arsenal",
    "bandpower-gear-drcif-500",
    "bandpower-gear-stc-aeon",
]
interval_based_classifiers = [
    ["intervalforestclassifier", "intervalforest"],
    "rstsf-500",
    ["rstsfclassifier", "rstsf", "r-stsf"],
    "rise-500",
    ["randomintervalspectralensembleclassifier", "rise"],
    "tsf-500",
    ["timeseriesforestclassifier", "tsf"],
    "cif-500",
    ["canonicalintervalforestclassifier", "cif"],
    "stsf-500",
    ["supervisedtimeseriesforest", "stsf"],
    "drcif-500",
    ["drcif", "drcifclassifier"],
    "drcif-unequal",
    "summary-intervals",
    ["randomintervals-500", "catch22-intervals-500"],
    ["randomintervalclassifier", "randomintervals", "catch22-intervals"],
    ["supervisedintervalclassifier", "supervisedintervals"],
    ["quantclassifier", "quant"],
    "drcif-pipeline",
    "fire",
    "fire-et",
    ["fire-cal", "firecalibrated"],
    "fire-cal-et",
    "fire-cal-ridge",
    "fire-fisher",
    "fire-fisher-20",
    "fire-fisher-60",
    ["fire2", "fire2classifier"],
    ["pulsar", "pulsarclassifier"],
    "pulsar-d1",
    "pulsar-200",
    "pulsar-fire",
]
other_classifiers = [
    ["dummyclassifier", "dummy", "dummyclassifier-aeon"],
    "dummyclassifier-tsml",
    "dummyclassifier-sklearn",
]
shapelet_based_classifiers = [
    "stc-2hour",
    ["shapelettransformclassifier", "stc"],
    "stc-unequal",
    "stc-aeon",
    ["rdstclassifier", "rdst"],
    ["randomshapeletforestclassifier", "randomshapeletforest", "rsf"],
    ["sastclassifier", "sast"],
    ["rsastclassifier", "rsast"],
]
vector_classifiers = [
    ["rotationforestclassifier", "rotationforest", "rotf"],
    ["ridgeclassifiercv", "ridgecv"],
    ["logisticregression", "logistic"],
    ["svc", "svm", "supportvectorclassifier"],
    ["randomforestclassifier", "randomforest", "rf"],
    ["prevalidatedridgeclassifier", "prevalidatedridge"],
]


def get_classifier_by_name(
    classifier_name,
    random_state=None,
    n_jobs=1,
    fit_contract=0,
    checkpoint=None,
    **kwargs,
):
    """Return a classifier matching a given input name.

    Basic way of creating a classifier to build using the default or alternative
    settings. This set up is to help with batch jobs for multiple problems and to
    facilitate easy reproducibility for use with run_classification_experiment.

    Generally, inputting a classifier class name will return said classifier with
    default settings.

    Parameters
    ----------
    classifier_name : str
        String indicating which classifier to be returned.
    random_state : int, RandomState instance or None, default=None
        Random seed or RandomState object to be used in the classifier if available.
    n_jobs: int, default=1
        The number of jobs to run in parallel for both classifier ``fit`` and
        ``predict`` if available. `-1` means using all processors.
    fit_contract: int, default=0
        Contract time in minutes for classifier ``fit`` if available.
    checkpoint: str or None, default=None
        Path to a checkpoint file to save the classifier if available. No checkpointing
        if None.
    **kwargs
        Additional keyword arguments to be passed to the classifier.

    Return
    ------
    classifier : A BaseClassifier.
        The classifier matching the input classifier name.
    """
    c = classifier_name.casefold()

    # -BP830, -BP140 (band-pass, needs sfreq) and -norm put a preprocessing step in
    # front of any classifier, e.g. RiemannianMDM-OAS-BP830 or CNN-norm
    from tsml_eval.estimators.classification._eeg_preprocessing import (
        preprocessed_classifier,
    )

    pipeline = preprocessed_classifier(
        c,
        lambda base, kw: get_classifier_by_name(
            base,
            random_state=random_state,
            n_jobs=n_jobs,
            fit_contract=fit_contract,
            checkpoint=checkpoint,
            **kw,
        ),
        random_state,
        kwargs,
    )
    if pipeline is not None:
        return pipeline

    if str_in_nested_list(convolution_based_classifiers, c):
        return _set_classifier_convolution_based(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(deep_learning_classifiers, c):
        return _set_classifier_deep_learning(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(dictionary_based_classifiers, c):
        return _set_classifier_dictionary_based(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(distance_based_classifiers, c):
        return _set_classifier_distance_based(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(feature_based_classifiers, c):
        return _set_classifier_feature_based(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(hybrid_classifiers, c):
        return _set_classifier_hybrid(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(interval_based_classifiers, c):
        return _set_classifier_interval_based(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(neuro_classifiers, c):
        return _set_classifier_neuro(c, random_state, n_jobs, kwargs)
    elif str_in_nested_list(other_classifiers, c):
        return _set_classifier_other(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(shapelet_based_classifiers, c):
        return _set_classifier_shapelet_based(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif str_in_nested_list(vector_classifiers, c):
        return _set_classifier_vector(
            c, random_state, n_jobs, fit_contract, checkpoint, kwargs
        )
    elif c.startswith("neuro:"):
        return _set_classifier_neuro_by_class_name(
            c.removeprefix("neuro:"), random_state, n_jobs, kwargs
        )
    elif c.startswith(("fire2-", "fire2full", "fire2joint", "fire-r-", "fire-w-", "fire-d-", "fire-fisher-", "fire-cov", "fire-ens-")):
        return _set_classifier_fire(c, random_state, n_jobs, kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_convolution_based(
    c, random_state, n_jobs, fit_contract, checkpoint, kwargs
):
    if c == "rocketclassifier" or c == "rocket":
        from aeon.classification.convolution_based import RocketClassifier

        return RocketClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "rocket-unequal":
        from tsml_eval._wip.unequal_length._rocket import RocketClassifier

        return RocketClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "minirocket" or c == "mini-rocket" or c == "minirocketclassifier":
        from aeon.classification.convolution_based import MiniRocketClassifier

        return MiniRocketClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "multirocket" or c == "multi-rocket" or c == "multirocketclassifier":
        from aeon.classification.convolution_based import MultiRocketClassifier

        return MultiRocketClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "arsenalclassifier" or c == "arsenal":
        from aeon.classification.convolution_based import Arsenal

        return Arsenal(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "arsenal-unequal":
        from tsml_eval._wip.unequal_length._arsenal4 import Arsenal

        return Arsenal(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "miniarsenal" or c == "mini-arsenal":
        from aeon.classification.convolution_based import Arsenal

        return Arsenal(
            rocket_transform="minirocket",
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "multiarsenal" or c == "multi-arsenal":
        from aeon.classification.convolution_based import Arsenal

        return Arsenal(
            rocket_transform="multirocket",
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "hydraclassifier" or c == "hydra":
        from aeon.classification.convolution_based import HydraClassifier

        return HydraClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif (
        c == "multirockethydraclassifier"
        or c == "multirockethydra"
        or c == "multirocket-hydra"
        or c == "mrhydra"
    ):
        from aeon.classification.convolution_based import MultiRocketHydraClassifier

        return MultiRocketHydraClassifier(
            random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "kgmtpclassifier" or c == "kgmtp":
        from aeon.classification.convolution_based import KGMTPClassifier

        return KGMTPClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_deep_learning(
    c, random_state, n_jobs, fit_contract, checkpoint, kwargs
):
    if c == "timecnnclassifier" or c == "timecnn" or c == "cnnclassifier" or c == "cnn":
        from aeon.classification.deep_learning import TimeCNNClassifier

        return TimeCNNClassifier(random_state=random_state, **kwargs)
    elif c == "fcnclassifier" or c == "fcnn":
        from aeon.classification.deep_learning import FCNClassifier

        return FCNClassifier(random_state=random_state, **kwargs)
    elif c == "mlpclassifier" or c == "mlp":
        from aeon.classification.deep_learning import MLPClassifier

        return MLPClassifier(random_state=random_state, **kwargs)
    elif c == "encoderclassifier" or c == "encoder":
        from aeon.classification.deep_learning import EncoderClassifier

        return EncoderClassifier(random_state=random_state, **kwargs)
    elif c == "resnetclassifier" or c == "resnet":
        from aeon.classification.deep_learning import ResNetClassifier

        return ResNetClassifier(random_state=random_state, **kwargs)
    elif c == "individualinceptionclassifier" or c == "singleinception":
        from aeon.classification.deep_learning import IndividualInceptionClassifier

        return IndividualInceptionClassifier(random_state=random_state, **kwargs)
    elif c in ("inceptiontimeclassifier", "inceptiontime", "it"):
        from aeon.classification.deep_learning import InceptionTimeClassifier

        return InceptionTimeClassifier(random_state=random_state, **kwargs)
    elif c == "h-inceptiontimeclassifier" or c == "h-inceptiontime":
        from aeon.classification.deep_learning import InceptionTimeClassifier

        return InceptionTimeClassifier(
            use_custom_filters=True, random_state=random_state, **kwargs
        )
    elif c == "litetimeclassifier" or c == "litetime":
        from aeon.classification.deep_learning import LITETimeClassifier

        return LITETimeClassifier(random_state=random_state, **kwargs)
    elif c == "litetime-mv":
        from aeon.classification.deep_learning import LITETimeClassifier

        return LITETimeClassifier(use_litemv=True, random_state=random_state, **kwargs)
    elif c == "individualliteclassifier" or c == "individuallite":
        from aeon.classification.deep_learning import IndividualLITEClassifier

        return IndividualLITEClassifier(random_state=random_state, **kwargs)
    elif c == "disjointcnnclassifier" or c == "disjointcnn":
        from aeon.classification.deep_learning import DisjointCNNClassifier

        return DisjointCNNClassifier(random_state=random_state, **kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_neuro(c, random_state, n_jobs, kwargs):
    if c in ("eegnetclassifier", "eegnet"):
        from aeon_neuro.classification.deep_learning import EEGNetClassifier

        return EEGNetClassifier(random_state=random_state, **kwargs)
    elif c in ("deepconvnetclassifier", "deepconvnet", "dcn"):
        from aeon_neuro.classification.deep_learning import DeepConvNetClassifier

        return DeepConvNetClassifier(random_state=random_state, **kwargs)
    elif c in ("eegconformerclassifier", "eegconformer"):
        from aeon_neuro.classification.deep_learning import EEGConformerClassifier

        return EEGConformerClassifier(random_state=random_state, **kwargs)
    elif c in ("cbramodclassifier", "cbramod"):
        from aeon_neuro.classification.deep_learning import CBraModClassifier

        return CBraModClassifier(random_state=random_state, **kwargs)
    elif c in ("labramclassifier", "labram"):
        from aeon_neuro.classification.deep_learning import LabramClassifier

        # ch_names can come from the command line as "FP1,FP2,...".
        if isinstance(kwargs.get("ch_names"), str):
            kwargs["ch_names"] = [n.strip() for n in kwargs["ch_names"].split(",")]
        return LabramClassifier(random_state=random_state, **kwargs)
    elif c in ("riemannianmdmclassifier", "riemannianmdm", "r-mdm"):
        from aeon_neuro.classification.distance_based import RiemannianMDMClassifier

        return RiemannianMDMClassifier(n_jobs=n_jobs, **kwargs)
    elif c in ("riemannianknnclassifier", "riemannianknn", "r-knn"):
        from aeon_neuro.classification.distance_based import RiemannianKNNClassifier

        return RiemannianKNNClassifier(n_jobs=n_jobs, **kwargs)
    elif c in (
        "riemannianmdm-oas",
        "r-mdm-oas",
        "riemannianknn-oas",
        "r-knn-oas",
        "riemannianmdm-lwf",
        "r-mdm-lwf",
        "riemannianknn-lwf",
        "r-knn-lwf",
    ):
        # Shrinkage covariances, which stay positive definite where the sample
        # covariance ("scm") is singular. -OAS is oracle approximating shrinkage, as
        # MOABB's MDM pipelines use; its shrinkage is derived assuming Gaussian data.
        # -LWF is Ledoit-Wolf, which makes no such assumption (TRACE uses it).
        from aeon_neuro.classification.distance_based import (
            RiemannianKNNClassifier,
            RiemannianMDMClassifier,
        )

        cls = RiemannianMDMClassifier if "mdm" in c else RiemannianKNNClassifier
        est = "lwf" if c.endswith("-lwf") else "oas"
        return cls(n_jobs=n_jobs, **{"covariance_estimator": est, **kwargs})
    elif c in (
        "cspclassifier",
        "csp",
        "csplda",
        "csprandomforestclassifier",
        "csprandomforest",
        "csprf",
        "cspsvmclassifier",
        "cspsvm",
        "csp-svm",
    ):
        from aeon_neuro.classification.feature_based import CSPClassifier

        if c in ("csprandomforestclassifier", "csprandomforest", "csprf"):
            from sklearn.ensemble import RandomForestClassifier

            classifier = RandomForestClassifier(
                random_state=random_state, n_jobs=n_jobs
            )
        elif c in ("cspsvmclassifier", "cspsvm", "csp-svm"):
            from sklearn.svm import SVC

            classifier = SVC(
                kernel="linear", probability=True, random_state=random_state
            )
        else:
            classifier = None
        kwargs.setdefault("classifier", classifier)
        return CSPClassifier(random_state=random_state, **kwargs)
    elif c in ("csp+lda", "csp+svm"):
        # The MOABB CSP pipelines (pipelines/CSP.yml and CSP_SVM_grid.yml): OAS
        # covariance per trial, averaged per class, six CSP filters, log-variance.
        from aeon_neuro.classification.feature_based import CSPClassifier

        if c == "csp+lda":
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

            classifier = LinearDiscriminantAnalysis()
        else:
            from sklearn.model_selection import GridSearchCV, StratifiedKFold
            from sklearn.svm import SVC

            # The search tunes the SVC on CSP features fitted to the whole training
            # set. MOABB also tunes the number of filters (2-8), fixed at 6 here.
            # probability=True so results files get probabilities; it does not
            # change the predictions, which come from the decision function.
            classifier = GridSearchCV(
                SVC(kernel="linear", probability=True, random_state=random_state),
                {"C": [0.5, 1, 1.5], "kernel": ["rbf", "linear"]},
                cv=StratifiedKFold(3, shuffle=True, random_state=random_state),
                n_jobs=n_jobs,
            )
        csp_kwargs = {
            "classifier": classifier,
            "n_components": 6,
            "reg": "oas",
            "cov_est": "epoch",
        }
        csp_kwargs.update(kwargs)
        return CSPClassifier(random_state=random_state, **csp_kwargs)
    elif c in ("xdawnclassifier", "xdawn", "xdawnlda"):
        from aeon_neuro.classification.feature_based import XDAWNClassifier

        return XDAWNClassifier(random_state=random_state, **kwargs)
    # NeuralBench and MOABB baselines, from aeon-neuro's experimental package (not
    # its public API). All need the dataset's sampling rate as sfreq.
    elif c in ("neuralbenchtslrclassifier", "tslr-nb"):
        from aeon_neuro.classification.experimental import NeuralBenchTSLRClassifier

        return NeuralBenchTSLRClassifier(
            n_jobs=n_jobs, random_state=random_state, **kwargs
        )
    elif c in ("neuralbenchxdawntslrclassifier", "xdawntslr-nb"):
        from aeon_neuro.classification.experimental import (
            NeuralBenchXdawnTSLRClassifier,
        )

        return NeuralBenchXdawnTSLRClassifier(
            n_jobs=n_jobs, random_state=random_state, **kwargs
        )
    elif c in ("neuralbenchcospectralrclassifier", "cospectralr-nb"):
        from aeon_neuro.classification.experimental import (
            NeuralBenchCoSpectraLRClassifier,
        )

        return NeuralBenchCoSpectraLRClassifier(
            n_jobs=n_jobs, random_state=random_state, **kwargs
        )
    elif c in ("tslr-nb-gcv", "xdawntslr-nb-gcv", "cospectralr-nb-gcv"):
        # the three NeuralBench LR baselines with C chosen by subject-grouped
        # inner CV instead of stratified folds over cases
        from tsml_eval.estimators.classification._subject_cv_lr import (
            SubjectCVCoSpectraLRClassifier,
            SubjectCVTSLRClassifier,
            SubjectCVXdawnTSLRClassifier,
            SubjectFolds,
        )

        _read_train_groups(kwargs)
        groups = kwargs.pop("train_groups")
        if groups is None:
            raise ValueError(f"{c} needs train_groups (subject IDs).")
        est = {
            "tslr-nb-gcv": SubjectCVTSLRClassifier,
            "xdawntslr-nb-gcv": SubjectCVXdawnTSLRClassifier,
            "cospectralr-nb-gcv": SubjectCVCoSpectraLRClassifier,
        }[c]
        return est(
            cv=SubjectFolds(groups),
            n_jobs=n_jobs,
            random_state=random_state,
            **kwargs,
        )
    elif c in ("moabbtslrclassifier", "tslr-moabb"):
        from aeon_neuro.classification.experimental import MOABBTSLRClassifier

        return MOABBTSLRClassifier(random_state=random_state, **kwargs)
    elif c in ("neuralbenchctnetclassifier", "ctnet-nb"):
        from aeon_neuro.classification.experimental import NeuralBenchCTNetClassifier

        _read_train_groups(kwargs)
        return NeuralBenchCTNetClassifier(random_state=random_state, **kwargs)
    elif c in (
        "cbramod-ft",
        "cbramod-ft-random",
        "labram-ft",
        "labram-ft-random",
        "reve-ft",
        "reve-ft-random",
        "luna-ft",
        "luna-ft-random",
        "eegpt-ft",
        "eegpt-ft-random",
        "biot-ft",
        "biot-ft-random",
    ):
        # Fine-tuned foundation models (NeuralBench's finetune_mean recipe); -random
        # is the random-weight control. Need sfreq, input_units, weights_path,
        # train_groups and, for spatial models, ordered ch_names.
        from aeon_neuro.classification import experimental

        cls = getattr(
            experimental,
            {
                "cbramod": "CBraModFineTuneClassifier",
                "labram": "LabramFineTuneClassifier",
                "reve": "REVEFineTuneClassifier",
                "luna": "LUNAFineTuneClassifier",
                "eegpt": "EEGPTFineTuneClassifier",
                "biot": "BIOTFineTuneClassifier",
            }[c.split("-")[0]],
        )
        _read_train_groups(kwargs)
        if isinstance(kwargs.get("ch_names"), str):
            kwargs["ch_names"] = [n.strip() for n in kwargs["ch_names"].split(",")]
        pretrained = not c.endswith("-random")
        if "pretrained" in kwargs and kwargs["pretrained"] != pretrained:
            raise ValueError(f"{c} requires pretrained={pretrained}")
        kwargs["pretrained"] = pretrained
        return cls(random_state=random_state, **kwargs)
    elif c in ("cbramod-ft-enc", "cbramod-ft-enc-random"):
        # CBraMod-FT with the head reading the encoder output, as in the authors'
        # fine-tuning code (proj_out replaced by the identity); see
        # https://github.com/braindecode/braindecode/issues/1541. Braindecode 2.0.0,
        # used for CBraMod-FT, applies the pretraining proj_out before the head.
        _read_train_groups(kwargs)
        pretrained = not c.endswith("-random")
        if "pretrained" in kwargs and kwargs["pretrained"] != pretrained:
            raise ValueError(f"{c} requires pretrained={pretrained}")
        kwargs["pretrained"] = pretrained
        return _cbramod_encoder_output()(random_state=random_state, **kwargs)
    elif c in ("cbramod-lp", "labram-lp", "labram-lp-mid16", "reve-lp", "luna-lp"):
        # Linear probes: the -FT classifiers (same preprocessing, mean-token linear
        # head, NeuralBench recipe, subject-wise early stopping) with the pretrained
        # encoder frozen, so only the head is trained. CBraMod-LP reads the encoder
        # output (as cbramod-ft-enc); LaBraM-LP-mid16 crops to the middle 16 s (as
        # labram-ft-mid16).
        _read_train_groups(kwargs)
        if isinstance(kwargs.get("ch_names"), str):
            kwargs["ch_names"] = [n.strip() for n in kwargs["ch_names"].split(",")]
        if kwargs.get("pretrained", True) is not True:
            raise ValueError(f"{c} requires pretrained=True")
        if c == "cbramod-lp":
            base = _cbramod_encoder_output()
        elif c == "labram-lp-mid16":
            base = _labram_middle_crop(16.0)
        else:
            from aeon_neuro.classification import experimental

            base = getattr(
                experimental,
                {
                    "labram": "LabramFineTuneClassifier",
                    "reve": "REVEFineTuneClassifier",
                    "luna": "LUNAFineTuneClassifier",
                }[c.split("-")[0]],
            )
        return _frozen_encoder(base)(random_state=random_state, **kwargs)
    elif c == "labram-ft-mid16":
        # LaBraM-FT on the middle 16 s of each case. The pretrained checkpoint has
        # 16 temporal embeddings (1 s patches at 200 Hz), so longer windows cannot
        # be passed whole; shorter windows are left unchanged.
        _read_train_groups(kwargs)
        if isinstance(kwargs.get("ch_names"), str):
            kwargs["ch_names"] = [n.strip() for n in kwargs["ch_names"].split(",")]
        return _labram_middle_crop(16.0)(random_state=random_state, **kwargs)
    elif c in neuralbench_deep_models:
        from aeon_neuro.classification.experimental import NeuralBenchDeepClassifier

        _read_train_groups(kwargs)
        return NeuralBenchDeepClassifier(
            model=neuralbench_deep_models[c], random_state=random_state, **kwargs
        )
    elif c in ("differentialentropyclassifier", "de-lr", "de-svm"):
        from aeon_neuro.classification.feature_based import (
            DifferentialEntropyClassifier,
        )

        if c == "de-svm" and "classifier" not in kwargs:
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import SVC

            kwargs["classifier"] = make_pipeline(
                StandardScaler(), SVC(probability=True, random_state=random_state)
            )
        return DifferentialEntropyClassifier(random_state=random_state, **kwargs)
    elif c in ("trcaclassifier", "trca"):
        from aeon_neuro.classification.distance_based import TRCAClassifier

        # deterministic: no random_state
        return TRCAClassifier(**kwargs)
    elif c == "fbtrca":
        from aeon_neuro.classification.distance_based import TRCAClassifier

        kwargs.setdefault("filter_bank", 5)
        return TRCAClassifier(**kwargs)
    elif c in ("trace", "traceclassifier"):
        from aeon_neuro.classification.distance_based import TRACE

        return TRACE(random_state=random_state, **kwargs)
    elif c in ("templateccaclassifier", "templatecca"):
        from aeon_neuro.classification.distance_based import TemplateCCAClassifier

        return TemplateCCAClassifier(**kwargs)
    elif c in moabb_pipelines:
        from aeon_neuro.classification.experimental import MOABBPipelineClassifier

        return MOABBPipelineClassifier(
            pipeline=moabb_pipelines[c],
            n_jobs=n_jobs,
            random_state=random_state,
            **kwargs,
        )
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _read_train_groups(kwargs):
    """Turn a train_groups file path (or "none") from the command line into IDs.

    The file has one subject ID per training case, whitespace separated, in TRAIN
    file order. The IDs make the early stopping validation split subject-wise.
    """
    groups = kwargs.get("train_groups")
    if isinstance(groups, str):
        if groups.casefold() == "none":
            kwargs["train_groups"] = None
        else:
            from pathlib import Path

            path = Path(groups).expanduser()
            kwargs["train_groups"] = path.read_text(encoding="utf-8").split()


def _cbramod_encoder_output():
    """Return a CBraModFineTuneClassifier subclass whose head reads the encoder output.

    Braindecode 2.0.0's CBraMod passes the encoder output through ``proj_out``, the
    pretraining reconstruction layer, before returning it; the CBraMod authors replace
    ``proj_out`` with the identity for fine-tuning (braindecode issue 1541, fixed in
    PR 1572). The pretrained weights are loaded first, including ``proj_out``, which
    is then replaced, so checkpoints load unchanged. d_model and the output dimension
    are both 200, so the head is unchanged. The subclass keeps CBraMod's constructor,
    so get_params and cloning behave as for CBraModFineTuneClassifier.
    """
    from aeon_neuro.classification.experimental import CBraModFineTuneClassifier

    class CBraModEncoderFineTuneClassifier(CBraModFineTuneClassifier):
        def _build_network(self, n_channels, n_timepoints, load_weights=True):
            from torch import nn

            network = super()._build_network(
                n_channels, n_timepoints, load_weights=load_weights
            )
            network.encoder.proj_out = nn.Identity()
            return network

    return CBraModEncoderFineTuneClassifier


def _encoder_stays_eval(module, mode=True):
    """Keep a frozen encoder in evaluation mode, replacing its ``train``."""
    return module


def _frozen_encoder(base):
    """Return a subclass of a foundation fine-tuning classifier with a frozen encoder.

    After the pretrained weights are loaded, the encoder's parameters stop requiring
    gradients and the encoder is kept in evaluation mode (no dropout), so only the
    linear head is trained, with the base class's preprocessing, recipe and early
    stopping. AdamW skips parameters without gradients, so the encoder is unchanged.
    """
    import types

    class FrozenEncoderClassifier(base):
        def _build_network(self, n_channels, n_timepoints, load_weights=True):
            network = super()._build_network(
                n_channels, n_timepoints, load_weights=load_weights
            )
            encoder = network.encoder
            for p in encoder.parameters():
                p.requires_grad_(False)
            encoder.eval()
            encoder.train = types.MethodType(_encoder_stays_eval, encoder)
            return network

    FrozenEncoderClassifier.__name__ = f"Frozen{base.__name__}"
    return FrozenEncoderClassifier


def _labram_middle_crop(seconds):
    """Return a LabramFineTuneClassifier subclass that keeps the middle seconds.

    Cases longer than ``seconds`` at the estimator's ``sfreq`` are cropped to the
    centred ``seconds`` before preprocessing, in both fit and predict; shorter cases
    are unchanged. The subclass keeps LaBraM's constructor, so get_params and
    cloning behave as for LabramFineTuneClassifier.
    """
    from aeon_neuro.classification.experimental import LabramFineTuneClassifier

    class LabramMiddleCropFineTuneClassifier(LabramFineTuneClassifier):
        def _middle(self, X):
            if self.sfreq is None:
                raise ValueError("labram-ft-mid16 needs sfreq to crop by seconds.")
            n_keep = int(round(seconds * self.sfreq))
            start = (X.shape[2] - n_keep) // 2
            return X[:, :, start : start + n_keep] if start > 0 else X

        def _fit(self, X, y):
            return super()._fit(self._middle(X), y)

        def _predict_proba(self, X):
            return super()._predict_proba(self._middle(X))

    return LabramMiddleCropFineTuneClassifier


def _set_classifier_neuro_by_class_name(c, random_state, n_jobs, kwargs):
    """Create an aeon-neuro classifier exported by its classification package."""
    from importlib import import_module
    from inspect import isclass, signature

    from aeon.classification.base import BaseClassifier
    from aeon_neuro import classification

    # Some classifiers, e.g. CBraModClassifier, are only exported by a subpackage.
    candidates = {}
    for package in ("deep_learning", "distance_based", "feature_based"):
        try:
            candidates.update(
                vars(import_module(f"{classification.__name__}.{package}"))
            )
        except ImportError:
            pass
    candidates.update(vars(classification))
    for classifier in candidates.values():
        if (
            isclass(classifier)
            and classifier.__name__.casefold() == c
            and classifier.__module__.startswith("aeon_neuro.")
            and issubclass(classifier, BaseClassifier)
        ):
            parameters = signature(classifier).parameters
            init_kwargs = kwargs.copy()
            if "random_state" in parameters:
                init_kwargs.setdefault("random_state", random_state)
            if "n_jobs" in parameters:
                init_kwargs.setdefault("n_jobs", n_jobs)
            return classifier(**init_kwargs)

    raise ValueError(f"UNKNOWN CLASSIFIER: neuro:{c} in get_classifier_by_name")


def _set_classifier_dictionary_based(
    c, random_state, n_jobs, fit_contract, checkpoint, kwargs
):
    if c == "bossensemble" or c == "boss":
        from aeon.classification.dictionary_based import BOSSEnsemble

        return BOSSEnsemble(
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "individualboss":
        from aeon.classification.dictionary_based import IndividualBOSS

        return IndividualBOSS(
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "contractableboss" or c == "cboss":
        from aeon.classification.dictionary_based import ContractableBOSS

        return ContractableBOSS(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "temporaldictionaryensemble" or c == "tde":
        from aeon.classification.dictionary_based import TemporalDictionaryEnsemble

        return TemporalDictionaryEnsemble(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "tde-unequal":
        from tsml_eval._wip.unequal_length._tde7 import TemporalDictionaryEnsemble

        return TemporalDictionaryEnsemble(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "individualtde":
        from aeon.classification.dictionary_based import IndividualTDE

        return IndividualTDE(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "weasel":
        from aeon.classification.dictionary_based import WEASEL

        return WEASEL(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "weasel-logistic":
        from aeon.classification.dictionary_based import WEASEL

        return WEASEL(
            random_state=random_state,
            n_jobs=n_jobs,
            support_probabilities=True,
            **kwargs,
        )
    elif c == "muse":
        from aeon.classification.dictionary_based import MUSE

        return MUSE(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "muse-logistic":
        from aeon.classification.dictionary_based import MUSE

        return MUSE(
            random_state=random_state,
            n_jobs=n_jobs,
            support_probabilities=True,
            **kwargs,
        )
    elif (
        c == "weasel_v2"
        or c == "weaseldilation"
        or c == "weasel-dilation"
        or c == "weasel-d"
    ):
        from aeon.classification.dictionary_based import WEASEL_V2

        return WEASEL_V2(
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "redcomets":
        from aeon.classification.dictionary_based import REDCOMETS

        return REDCOMETS(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "redcomets-500":
        from aeon.classification.dictionary_based import REDCOMETS

        return REDCOMETS(
            n_trees=500, random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "mrseqlclassifier" or c == "mrseql":
        from aeon.classification.dictionary_based import MrSEQLClassifier

        return MrSEQLClassifier(**kwargs)
    elif c == "mrsqmclassifier" or c == "mrsqm":
        from aeon.classification.dictionary_based import MrSQMClassifier

        return MrSQMClassifier(random_state=random_state, **kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_distance_based(
    c, random_state, n_jobs, fit_contract, checkpoint, kwargs
):
    if c == "kneighborstimeseriesclassifier" or c == "dtw" or c == "1nn-dtw":
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

        return KNeighborsTimeSeriesClassifier(distance="dtw", n_jobs=n_jobs, **kwargs)
    elif c == "ed" or c == "1nn-euclidean" or c == "1nn-ed":
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

        return KNeighborsTimeSeriesClassifier(
            distance="euclidean", n_jobs=n_jobs, **kwargs
        )
    elif c == "msm" or c == "1nn-msm":
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

        return KNeighborsTimeSeriesClassifier(distance="msm", n_jobs=n_jobs, **kwargs)
    elif c == "twe" or c == "1nn-twe":
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

        return KNeighborsTimeSeriesClassifier(distance="twe", n_jobs=n_jobs, **kwargs)
    elif c == "elasticensemble" or c == "ee":
        from aeon.classification.distance_based import ElasticEnsemble

        return ElasticEnsemble(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "1nn-dtw-cv":
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
        from sklearn.model_selection import GridSearchCV

        param_grid = {"distance_params": [{"window": x / 100} for x in range(0, 100)]}
        return GridSearchCV(
            estimator=KNeighborsTimeSeriesClassifier(),
            param_grid=param_grid,
            scoring="accuracy",
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "grailclassifier" or c == "grail":
        from tsml.distance_based import GRAILClassifier

        return GRAILClassifier(**kwargs)
    elif c == "proximitytree" or c == "proximitytreeclassifier":
        from aeon.classification.distance_based import ProximityTree

        return ProximityTree(random_state=random_state, **kwargs)

    elif c == "proximityforest" or c == "pf":
        from aeon.classification.distance_based import ProximityForest

        return ProximityForest(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "proximityforest2" or c == "pf2":
        from tsml_eval._wip.pf._pf2 import ProximityForest2

        return ProximityForest2(random_state=random_state, n_jobs=n_jobs, **kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_feature_based(
    c, random_state, n_jobs, fit_contract, checkpoint, kwargs
):
    if c == "summary-500":
        from aeon.classification.feature_based import SummaryClassifier
        from sklearn.ensemble import RandomForestClassifier

        return SummaryClassifier(
            estimator=RandomForestClassifier(n_estimators=500),
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "summaryclassifier" or c == "summary":
        from aeon.classification.feature_based import SummaryClassifier

        return SummaryClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "catch22-500":
        from aeon.classification.feature_based import Catch22Classifier
        from sklearn.ensemble import RandomForestClassifier

        return Catch22Classifier(
            estimator=RandomForestClassifier(n_estimators=500),
            outlier_norm=False,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "catch22classifier" or c == "catch22":
        from aeon.classification.feature_based import Catch22Classifier

        return Catch22Classifier(
            outlier_norm=False, random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "catch22-outlier":
        from aeon.classification.feature_based import Catch22Classifier

        return Catch22Classifier(
            outlier_norm=True, random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "freshprinceclassifier" or c == "freshprince":
        from aeon.classification.feature_based import FreshPRINCEClassifier

        return FreshPRINCEClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "freshprince-unequal":
        from tsml_eval._wip.unequal_length._fresh_prince import FreshPRINCEClassifier

        return FreshPRINCEClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "freshprince-500":
        from aeon.classification.feature_based import FreshPRINCEClassifier

        return FreshPRINCEClassifier(
            n_estimators=500, random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "tsfresh-nofs":
        from aeon.classification.feature_based import TSFreshClassifier

        return TSFreshClassifier(
            relevant_feature_extractor=False,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "tsfreshclassifier" or c == "tsfresh":
        from aeon.classification.feature_based import TSFreshClassifier

        return TSFreshClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "signatureclassifier" or c == "signatures":
        from aeon.classification.feature_based import SignatureClassifier

        return SignatureClassifier(random_state=random_state, **kwargs)
    elif c == "tdmvdcclassifier" or c == "tdmvdc":
        from aeon.classification.feature_based import TDMVDCClassifier

        return TDMVDCClassifier(n_jobs=n_jobs, **kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_hybrid(c, random_state, n_jobs, fit_contract, checkpoint, kwargs):
    if c.startswith(("gear-", "bandpower-gear-")):
        from tsml_eval.estimators.classification.channel_reduction import (
            GEARComponentClassifier,
        )

        transform, _, component = c.partition("gear-")
        return GEARComponentClassifier(
            component=component,
            transform="bandpower" if transform else None,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "hivecotev1" or c == "hc1":
        from aeon.classification.hybrid import HIVECOTEV1

        return HIVECOTEV1(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "hivecotev2" or c == "hc2":
        from aeon.classification.hybrid import HIVECOTEV2

        return HIVECOTEV2(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "hivecotev2notde" or c == "hc2-notde-500-pc":
        # HIVE-COTE 2 without TDE (Arsenal, DrCIF-500, STC) and prior correction 0.5,
        # fitted in memory: the counterpart of HC2-noTDE-500-pc built from files
        from tsml_eval.estimators.classification.hybrid import HIVECOTEV2NoTDE

        return HIVECOTEV2NoTDE(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "rist-aeon":
        from aeon.classification.hybrid import RISTClassifier

        return RISTClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "ristclassifier" or c == "rist" or c == "rist-extrat":
        from aeon.classification.hybrid import RISTClassifier
        from sklearn.ensemble import ExtraTreesClassifier

        return RISTClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            estimator=ExtraTreesClassifier(n_estimators=500, criterion="entropy"),
            **kwargs,
        )
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


# short codes for the 14 features of FIRE's minimal pool, for "-x<code>" ablation
_FIRE_FEATURE_CODES = {
    "mean": "row_mean",
    "std": "row_std",
    "slope": "row_slope",
    "median": "row_median",
    "iqr": "row_iqr",
    "min": "row_numba_min",
    "max": "row_numba_max",
    "mcross": "row_mean_crossing",
    "pabove": "row_prop_above_mean",
    "fc3": "FC_LocalSimple_mean3_stderr",
    "trev": "CO_trev_1_num",
    "centroid": "SP_Summaries_welch_rect_centroid",
    "f1ecac": "CO_f1ecac",
    "firstmin": "CO_FirstMin_ac",
}


def _set_classifier_fire(c, random_state, n_jobs, kwargs):
    # FIRE rebuilt (tsml_eval/_wip/fire): "fire2" uses every representation,
    # "fire2-base+diff1+henv" the representations named after the dash. Options go
    # between "fire2" and the dash: "joint" stacks the modules' features into one
    # forest, "full" predicts with a forest refitted on all cases, as in
    # "fire2jointfull-base+diff1+pgram".
    import re

    # "fire-cov[-all][-pp<n>][-rot][-<n_random>][-e<embed_dim>]": the covariance (tangent-space) module
    # on its own: whole series, TRACE-style equal segments, n_random random intervals
    if c.startswith("fire-ens-"):
        # "fire-ens-<cov name>[-w<k>]": the FIRE base and FIRE-<cov name> as two
        # members, probabilities weighted k:1 (default 1:1)
        from tsml_eval._wip.classification._fire_covariance import FIREPlusCovariance

        mw = re.search(r"-w(\d+)$", c)
        name = c[len("fire-ens-") : mw.start() if mw else None]
        base = "fire-fisher-60-w-d-eta2rank-r-base+hlocal+periodogram"
        return FIREPlusCovariance(
            fire=get_classifier_by_name(base, random_state=random_state, n_jobs=n_jobs),
            covariance=get_classifier_by_name(
                f"fire-{name}", random_state=random_state, n_jobs=n_jobs
            ),
            weights=(float(mw.group(1)) if mw else 1.0, 1.0),
            **kwargs,
        )
    mpp = re.search(r"-pp(\d+)", c) if c.startswith("fire-cov") else None
    if mpp:
        # "-pp<n>": every interval at least n points per channel (default 5)
        kwargs = {"points_per_dim": int(mpp.group(1)), **kwargs}
        c = c.replace(mpp.group(0), "", 1)
    if c.startswith("fire-cov") and "-all" in c:
        # "-all": every channel in every interval (no random subsets)
        kwargs = {"max_channels": None, **kwargs}
        c = c.replace("-all", "", 1)
    if c.startswith("fire-cov") and "-rot" in c:
        # "-rot" adds a rotation forest head
        kwargs = {"rotation": True, **kwargs}
        c = c.replace("-rot", "", 1)
    m = re.fullmatch(r"fire-cov(?:-(\d+))?(?:-e(\d+))?", c)
    if m:
        from tsml_eval._wip.classification._fire_covariance import FIRECovariance

        if m.group(1):
            kwargs = {"n_random": int(m.group(1)), **kwargs}
        if m.group(2):
            kwargs = {"embed_dim": int(m.group(2)), **kwargs}
        return FIRECovariance(random_state=random_state, n_jobs=n_jobs, **kwargs)

    m = re.fullmatch(r"fire2(joint)?(full)?(?:-(.+))?", c)
    if c == "fire2classifier" or m:
        from tsml_eval._wip.fire import FIRE2Classifier

        if m:
            kwargs = {"joint": bool(m[1]), "refit_full": bool(m[2]), **kwargs}
            if m[3]:
                from tsml_eval._wip.fire._fire import check_module_name

                reps = tuple(m[3].split("+"))
                for rep in reps:
                    check_module_name(rep)  # fail on a typo before any job runs
                kwargs = {"representations": reps, **kwargs}
        return FIRE2Classifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    # July FIRE (copied unchanged from ajb/drcif) and its calibrated-head variants
    if c == "fire":
        from tsml_eval._wip.classification import FIRE

        return FIRE(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "fire-et":
        from tsml_eval._wip.classification import FIRE

        return FIRE(
            heads=("extratrees",), random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "fire-cal" or c == "firecalibrated":
        from tsml_eval._wip.classification import FIRECalibrated

        return FIRECalibrated(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "fire-cal-et":
        from tsml_eval._wip.classification import FIRECalibrated

        return FIRECalibrated(
            heads=("extratrees",), random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "fire-cal-ridge":
        from tsml_eval._wip.classification import FIRECalibrated

        return FIRECalibrated(
            heads=("ridge",), random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    # July FIRE on chosen representations, e.g. "fire-r-base+hlocal+periodogram";
    # "-w" adds the whole-series interval, "-d" the dilated intervals
    elif re.fullmatch(r"fire(-w)?(-d)?-r-.+", c):
        from tsml_eval._wip.classification import FIRE

        m = re.fullmatch(r"fire(-w)?(-d)?-r-(.+)", c)
        reps = tuple(m[3].split("+"))
        valid = ("base", "diff1", "diff2", "periodogram", "hilbert", "hlocal", "ar", "fftre", "fftim", "arres")
        for rep in reps:
            if rep not in valid:  # fail on a typo before any job runs
                raise ValueError(f"Unknown representation {rep!r}, valid: {valid}")
        return FIRE(
            representations=reps,
            whole_series=bool(m[1]),
            dilated_intervals=bool(m[2]),
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    # "fire-fisher[-<pct>][-et][-w][-d][-dl][-wd][-p][-ph[<trees>]][-rf<k>][-l<floor>][-u][-r-<rep>+<rep>]": percentage kept
    # (default 40), ExtraTrees head only, whole-series interval, dilated intervals,
    # wide (32 to 128) dilated intervals, dyadic partitions, PULSAR's heads, and
    # representations
    elif c == "fire-fisher" or c.startswith("fire-fisher-"):
        import re

        excluded = re.findall(r"-x([a-z0-9]+)(?=-)", c)
        if excluded:
            # feature ablation: "-x<code>" drops one feature from the pool
            unknown = [x for x in excluded if x not in _FIRE_FEATURE_CODES]
            if unknown:
                raise ValueError(f"Unknown FIRE feature codes {unknown}")
            kwargs = {
                "exclude_features": tuple(_FIRE_FEATURE_CODES[x] for x in excluded),
                **kwargs,
            }
            c = re.sub(r"-x[a-z0-9]+(?=-)", "", c)
        m_ip = re.search(r"-ip(\d+(?:\.\d+)?)(?=-)", c)
        if m_ip:
            # interval pruning: keep this percentage of intervals, all columns
            kwargs = {"interval_selection_percentage": float(m_ip[1]), **kwargs}
            c = c.replace(m_ip[0], "", 1)
        m_ix = re.search(r"-ix(\d+)(?=-)", c)
        if m_ix:
            # oversample random and dilated intervals by this factor
            kwargs = {"interval_multiplier": int(m_ix[1]), **kwargs}
            c = c.replace(m_ix[0], "", 1)
        if "-cawpe-" in c:
            # CAWPE head weighting (train accuracy to the fourth power)
            kwargs = {"head_weighting": "cawpe", **kwargs}
            c = c.replace("-cawpe-", "-", 1)
        if "-cov-" in c:
            # cross-channel covariance block in the shared matrix (multivariate)
            kwargs = {"covariance_block": True, **kwargs}
            c = c.replace("-cov-", "-", 1)
        if "-tr-" in c:
            # RidgeClassifierCV with a leave-one-out fitted softmax temperature
            kwargs = {"heads": ("extratrees", "tridge"), **kwargs}
            c = c.replace("-tr-", "-", 1)
        if "-pr-" in c:
            # prevalidated ridge in place of RidgeClassifierCV + softmax
            kwargs = {"heads": ("extratrees", "pridge"), **kwargs}
            c = c.replace("-pr-", "-", 1)
        if "-rot-" in c:
            # add a rotation-forest-on-subsets head to the others
            kwargs = {
                **kwargs,
                "heads": tuple(kwargs.get("heads", ("extratrees", "ridge")))
                + ("rotf",),
            }
            c = c.replace("-rot-", "-", 1)
        for flag, score in (("-eta2rank-", "eta2rank"), ("-eta2-", "eta2")):
            if flag in c:
                # selection score: share of variance explained (or on ranks)
                kwargs = {"selection_score": score, **kwargs}
                c = c.replace(flag, "-", 1)
                break
        if "-dl-" in c:
            # "-dl": the dilated set takes its dilation after its location
            kwargs = {"dilation_scheme": "located", **kwargs}
            c = c.replace("-dl-", "-d-", 1)

        from tsml_eval._wip.classification._fire_fisher import FIREFisher

        m = re.fullmatch(
            r"fire-fisher(?:-(\d+(?:\.\d+)?))?(-et)?(-w)?(-d)?(-wd)?(-p)?(-ph(\d+)?)?(?:-rf(\d+))?(?:-l(\d+))?(-u)?(?:-r-(.+))?", c
        )
        if m is None:
            raise ValueError(f"UNKNOWN CLASSIFIER: {c}")
        if m[3]:
            kwargs = {"whole_series": True, **kwargs}
        if m[4]:
            kwargs = {"dilated_intervals": True, **kwargs}
        if m[5]:
            kwargs = {"wide_dilated_intervals": True, **kwargs}
        if m[6]:
            kwargs = {"dyadic_partitions": True, **kwargs}
        if m[7]:
            # PULSAR's heads: 5-fold sigmoid calibration of both heads, with 50
            # trees per forest as PULSAR, or the number given ("-ph200")
            n_trees = int(m[8]) if m[8] else 50
            kwargs = {"pulsar_head": True, "n_estimators": n_trees, **kwargs}
        if m[9]:
            # receptive fields: PULSAR local-statistic series per representation
            kwargs = {"local_series": int(m[9]), **kwargs}
        if m[10]:
            # minimum interval length floor (catch22 gates: 25 or 45)
            kwargs = {"length_floor": int(m[10]), **kwargs}
        if m[11]:
            # uniform coverage of positions for random and dilated intervals
            kwargs = {"uniform_positions": True, **kwargs}
        if m[12]:
            reps = tuple(m[12].split("+"))
            valid = ("base", "diff1", "diff2", "periodogram", "hilbert", "hlocal", "ar", "fftre", "fftim", "arres")
            for rep in reps:
                if rep not in valid:  # fail on a typo before any job runs
                    raise ValueError(f"Unknown representation {rep!r}, valid: {valid}")
            kwargs = {"representations": reps, **kwargs}
        if m[2]:
            kwargs = {"heads": ("extratrees",), **kwargs}
        return FIREFisher(
            feature_selection_percentage=float(m[1]) if m[1] else 40,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )


def _set_classifier_interval_based(
    c, random_state, n_jobs, fit_contract, checkpoint, kwargs
):
    if c.startswith("fire"):
        return _set_classifier_fire(c, random_state, n_jobs, kwargs)
    if c == "pulsar" or c == "pulsarclassifier":
        # baseline, copied unchanged from ajb/drcif
        from tsml_eval._wip.classification._pulsar import PULSARClassifier

        return PULSARClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    if c == "pulsar-d1":
        # PULSAR without receptive fields: undilated 7/9/11-point windows only
        from tsml_eval._wip.classification._pulsar import PULSARClassifier

        return PULSARClassifier(
            max_dilation=1, random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    if c == "pulsar-fire":
        # PULSAR with the best FIRE's interval features added to its Fisher pool
        from tsml_eval._wip.classification._pulsar_fire import PULSARFIRE

        return PULSARFIRE(random_state=random_state, n_jobs=n_jobs, **kwargs)
    if c == "pulsar-200":
        # PULSAR with 200 trees per forest (default 50), for a matched-head
        # comparison with FIRE's 200-tree ExtraTrees; calibration unchanged
        from tsml_eval._wip.classification._pulsar import PULSARClassifier

        return PULSARClassifier(
            n_estimators=200, random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    if c == "rstsf-500":
        from aeon.classification.interval_based import RSTSF

        return RSTSF(
            n_estimators=500, random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "rstsfclassifier" or c == "rstsf" or c == "r-stsf":
        from aeon.classification.interval_based import RSTSF

        return RSTSF(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "rise-500":
        from aeon.classification.interval_based import (
            RandomIntervalSpectralEnsembleClassifier,
        )

        return RandomIntervalSpectralEnsembleClassifier(
            n_estimators=500,
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "randomintervalspectralensembleclassifier" or c == "rise":
        from aeon.classification.interval_based import (
            RandomIntervalSpectralEnsembleClassifier,
        )

        return RandomIntervalSpectralEnsembleClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "tsf-500":
        from aeon.classification.interval_based import TimeSeriesForestClassifier

        return TimeSeriesForestClassifier(
            n_estimators=500,
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "timeseriesforestclassifier" or c == "tsf":
        from aeon.classification.interval_based import TimeSeriesForestClassifier

        return TimeSeriesForestClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "cif-500":
        from aeon.classification.interval_based import CanonicalIntervalForestClassifier

        return CanonicalIntervalForestClassifier(
            n_estimators=500,
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "canonicalintervalforestclassifier" or c == "cif":
        from aeon.classification.interval_based import CanonicalIntervalForestClassifier

        return CanonicalIntervalForestClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "stsf-500":
        from aeon.classification.interval_based import SupervisedTimeSeriesForest

        return SupervisedTimeSeriesForest(
            n_estimators=500,
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "supervisedtimeseriesforest" or c == "stsf":
        from aeon.classification.interval_based import SupervisedTimeSeriesForest

        return SupervisedTimeSeriesForest(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "drcif-500":
        from aeon.classification.interval_based import DrCIFClassifier

        return DrCIFClassifier(
            n_estimators=500,
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "drcif" or c == "drcifclassifier":
        from aeon.classification.interval_based import DrCIFClassifier

        return DrCIFClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "drcif-unequal":
        from tsml_eval._wip.unequal_length._drcif6 import DrCIFClassifier

        return DrCIFClassifier(
            n_estimators=500,
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "summary-intervals":
        from aeon.classification.interval_based import RandomIntervalClassifier
        from aeon.transformations.collection.feature_based import SevenNumberSummary
        from sklearn.ensemble import RandomForestClassifier

        return RandomIntervalClassifier(
            features=SevenNumberSummary(),
            estimator=RandomForestClassifier(n_estimators=500),
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "randomintervals-500" or c == "catch22-intervals-500":
        from aeon.classification.interval_based import RandomIntervalClassifier
        from sklearn.ensemble import RandomForestClassifier

        return RandomIntervalClassifier(
            estimator=RandomForestClassifier(n_estimators=500),
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif (
        c == "randomintervalclassifier"
        or c == "randomintervals"
        or c == "catch22-intervals"
    ):
        from aeon.classification.interval_based import RandomIntervalClassifier

        return RandomIntervalClassifier(
            random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "intervalforestclassifier" or c == "intervalforest":
        from aeon.classification.interval_based import IntervalForestClassifier

        return IntervalForestClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "supervisedintervalclassifier" or c == "supervisedintervals":
        from aeon.classification.interval_based import SupervisedIntervalClassifier

        return SupervisedIntervalClassifier(
            random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "quantclassifier" or c == "quant":
        from aeon.classification.interval_based import QUANTClassifier

        return QUANTClassifier(random_state=random_state, **kwargs)

    elif c == "drcif-pipeline":
        import numpy as np
        from aeon.transformations.collection import (
            ARCoefficientTransformer,
            PeriodogramTransformer,
        )
        from aeon.transformations.collection.feature_based import Catch22
        from aeon.utils.numba.general import first_order_differences_3d
        from aeon.utils.numba.stats import (
            row_iqr,
            row_mean,
            row_median,
            row_numba_max,
            row_numba_min,
            row_ppv,
            row_slope,
            row_std,
        )
        from sklearn.ensemble import ExtraTreesClassifier
        from tsml.interval_based import RandomIntervalClassifier
        from tsml.transformations import FunctionTransformer

        def sqrt_times_15_plus_5_mv(X):
            return int(
                np.sqrt(X.shape[2]) * np.sqrt(X.shape[1]) * 15 + 5
            )  # pragma: no cover

        interval_features = [
            Catch22(outlier_norm=True, replace_nans=True),
            row_mean,
            row_std,
            row_slope,
            row_median,
            row_iqr,
            row_numba_min,
            row_numba_max,
            row_ppv,
        ]
        series_transformers = [
            None,
            FunctionTransformer(func=first_order_differences_3d, validate=False),
            PeriodogramTransformer(),
            ARCoefficientTransformer(replace_nan=True),
        ]

        return RandomIntervalClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            n_intervals=sqrt_times_15_plus_5_mv,
            features=interval_features,
            series_transformers=series_transformers,
            estimator=ExtraTreesClassifier(n_estimators=500, criterion="entropy"),
            **kwargs,
        )

    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_other(c, random_state, n_jobs, fit_contract, checkpoint, kwargs):
    if c == "dummyclassifier" or c == "dummy" or c == "dummyclassifier-aeon":
        from aeon.classification import DummyClassifier

        return DummyClassifier(random_state=random_state, **kwargs)
    elif c == "dummyclassifier-tsml":
        from tsml.dummy import DummyClassifier

        return DummyClassifier(random_state=random_state, **kwargs)
    elif c == "dummyclassifier-sklearn":
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(random_state=random_state, **kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_shapelet_based(
    c, random_state, n_jobs, fit_contract, checkpoint, kwargs
):
    if c == "stc-2hour":
        from tsml_eval._wip.shapelets.early_abandon._stc3 import (
            ShapeletTransformClassifier,
        )

        return ShapeletTransformClassifier(
            transform_limit_in_minutes=120,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
    elif c == "shapelettransformclassifier" or c == "stc":
        from tsml_eval._wip.shapelets.early_abandon._stc3 import (
            ShapeletTransformClassifier,
        )

        return ShapeletTransformClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "stc-aeon":
        from aeon.classification.shapelet_based import ShapeletTransformClassifier

        return ShapeletTransformClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "stc-unequal":
        from tsml_eval._wip.unequal_length._stc7 import ShapeletTransformClassifier

        return ShapeletTransformClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "rdstclassifier" or c == "rdst":
        from aeon.classification.shapelet_based import RDSTClassifier

        return RDSTClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif (
        c == "randomshapeletforestclassifier"
        or c == "randomshapeletforest"
        or c == "rsf"
    ):
        from tsml.shapelet_based import RandomShapeletForestClassifier

        return RandomShapeletForestClassifier(
            random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "sastclassifier" or c == "sast":
        from aeon.classification.shapelet_based import SASTClassifier

        return SASTClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    elif c == "rsastclassifier" or c == "rsast":
        from aeon.classification.shapelet_based import RSASTClassifier

        return RSASTClassifier(random_state=random_state, n_jobs=n_jobs, **kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")


def _set_classifier_vector(c, random_state, n_jobs, fit_contract, checkpoint, kwargs):
    if (
        c == "rotationforestclassifier" or c == "rotationforest" or c == "rotf"
    ) and checkpoint:
        # the same model, as an aeon classifier that can checkpoint and resume (the
        # sklearn route below is wrapped in a fresh clone, so it cannot); needs an
        # aeon with checkpointing, e.g. the ajb/hc2-components-checkpoint branch
        from tsml_eval.estimators.classification._checkpointed_rotation_forest import (
            CheckpointedRotationForestClassifier,
        )

        return CheckpointedRotationForestClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "rotationforestclassifier" or c == "rotationforest" or c == "rotf":
        from aeon.classification.sklearn import RotationForestClassifier

        return RotationForestClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            time_limit_in_minutes=fit_contract,
            **kwargs,
        )
    elif c == "ridgeclassifiercv" or c == "ridgecv":
        from sklearn.linear_model import RidgeClassifierCV

        return RidgeClassifierCV(**kwargs)
    elif c == "logisticregression" or c == "logistic":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(random_state=random_state, **kwargs)
    elif c in ("svc", "svm", "supportvectorclassifier"):
        from sklearn.svm import SVC

        # probability=True so results files get probability estimates.
        return SVC(probability=True, random_state=random_state, **kwargs)
    elif c in ("randomforestclassifier", "randomforest", "rf"):
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            random_state=random_state, n_jobs=n_jobs, **kwargs
        )
    elif c == "prevalidatedridgeclassifier" or c == "prevalidatedridge":
        from aeon.classification.sklearn import PrevalidatedRidgeClassifier

        return PrevalidatedRidgeClassifier(**kwargs)
    else:
        raise ValueError(f"UNKNOWN CLASSIFIER: {c} in get_classifier_by_name")
