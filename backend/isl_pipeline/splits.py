import math
import random
from collections import defaultdict

from .schemas import (
    ClinicalVocabularyManifest,
    ProcessedSequenceIndexEntry,
    SplitSummary,
)


def _is_clinical_sample(
    sample: ProcessedSequenceIndexEntry,
    clinical_vocab: ClinicalVocabularyManifest | None,
) -> bool:
    if sample.clinical_domain:
        return True
    if clinical_vocab is None:
        return False

    reserved_labels = {t.strip().lower() for t in clinical_vocab.reserved_labels if t.strip()}
    reserved_glosses = {t.strip().lower() for t in clinical_vocab.reserved_glosses if t.strip()}

    if sample.label.strip().lower() in reserved_labels:
        return True

    sample_glosses = {g.strip().lower() for g in sample.gloss_tokens if g.strip()}
    if reserved_glosses and (sample_glosses & reserved_glosses):
        return True

    return False


def create_signer_independent_splits(
    samples: list[ProcessedSequenceIndexEntry],
    clinical_vocab: ClinicalVocabularyManifest | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> SplitSummary:
    """
    Creates reproducible train, validation, and test splits strictly grouped by
    signer_id (zero signer overlap across splits) and keeps clinical evaluation
    vocabulary samples isolated from training data.
    """
    if not samples:
        raise ValueError("Cannot create splits from an empty sample list.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if not math.isclose(ratio_sum, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio must equal 1.0 (got {ratio_sum})."
        )
    if train_ratio <= 0.0 or val_ratio < 0.0 or test_ratio < 0.0:
        raise ValueError("Split ratios must be non-negative and train_ratio > 0.")

    seen_ids: set[str] = set()
    clinical_eval: list[ProcessedSequenceIndexEntry] = []
    general_samples: list[ProcessedSequenceIndexEntry] = []

    for sample in samples:
        if not sample.sample_id.strip():
            raise ValueError("Sample has an empty sample_id.")
        if sample.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id '{sample.sample_id}' in split input.")
        seen_ids.add(sample.sample_id)

        if not sample.signer_id.strip():
            raise ValueError(f"Sample '{sample.sample_id}' has an empty signer_id.")
        if not sample.label.strip():
            raise ValueError(f"Sample '{sample.sample_id}' has an empty label.")
        if sample.sequence_length <= 0:
            raise ValueError(
                f"Sample '{sample.sample_id}' has invalid sequence_length={sample.sequence_length}."
            )

        if _is_clinical_sample(sample, clinical_vocab):
            clinical_eval.append(sample)
        else:
            general_samples.append(sample)

    clinical_signers = {s.signer_id for s in clinical_eval}

    # Group general samples by signer_id; exclude any signer present in clinical_eval
    # from the training split to avoid cross-domain signer leakage if requested.
    by_signer: dict[str, list[ProcessedSequenceIndexEntry]] = defaultdict(list)
    for sample in general_samples:
        by_signer[sample.signer_id].append(sample)

    distinct_signers = sorted(by_signer.keys())
    required_splits = 1 + (1 if val_ratio > 0 else 0) + (1 if test_ratio > 0 else 0)
    if general_samples and len(distinct_signers) < required_splits:
        raise ValueError(
            f"Insufficient distinct signers ({len(distinct_signers)}) to form "
            f"{required_splits} signer-independent splits without leakage."
        )

    rng = random.Random(seed)
    shuffled_signers = list(distinct_signers)
    rng.shuffle(shuffled_signers)

    # Prefer placing any signer who also recorded clinical_eval data into test/val
    # rather than train so training never sees clinical evaluation signers.
    non_clinical_signers = [s for s in shuffled_signers if s not in clinical_signers]
    shared_signers = [s for s in shuffled_signers if s in clinical_signers]
    ordered_for_train_first = non_clinical_signers + shared_signers

    n_signers = len(ordered_for_train_first)
    n_train = max(1, round(n_signers * train_ratio)) if n_signers > 0 else 0
    if val_ratio > 0 and test_ratio > 0 and n_signers >= 3:
        n_train = min(n_train, n_signers - 2)
        n_val = max(1, round(n_signers * val_ratio))
        n_val = min(n_val, n_signers - n_train - 1)
        n_test = n_signers - n_train - n_val
    elif (val_ratio > 0 or test_ratio > 0) and n_signers >= 2:
        n_train = min(n_train, n_signers - 1)
        n_val = (n_signers - n_train) if val_ratio > 0 else 0
        n_test = n_signers - n_train - n_val
    else:
        n_val = 0
        n_test = 0

    train_signers = set(ordered_for_train_first[:n_train])
    val_signers = set(ordered_for_train_first[n_train : n_train + n_val])
    test_signers = set(ordered_for_train_first[n_train + n_val :])

    if (train_signers & val_signers) or (train_signers & test_signers) or (val_signers & test_signers):
        raise AssertionError("Signer leakage detected across splits.")

    train_samples: list[ProcessedSequenceIndexEntry] = []
    val_samples: list[ProcessedSequenceIndexEntry] = []
    test_samples: list[ProcessedSequenceIndexEntry] = []

    for signer_id in distinct_signers:
        items = by_signer[signer_id]
        if signer_id in train_signers:
            train_samples.extend(items)
        elif signer_id in val_signers:
            val_samples.extend(items)
        else:
            test_samples.extend(items)

    return SplitSummary(
        seed=seed,
        clinical_eval_isolation=True,
        train=train_samples,
        validation=val_samples,
        test=test_samples,
        clinical_eval=clinical_eval,
        signer_groups={
            "train": sorted(train_signers),
            "validation": sorted(val_signers),
            "test": sorted(test_signers),
            "clinical_eval": sorted(clinical_signers),
        },
    )
