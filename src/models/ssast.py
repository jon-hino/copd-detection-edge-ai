from transformers import ASTForAudioClassification


def get_ssast_tiny(num_classes=2):
    return ASTForAudioClassification.from_pretrained(
        "Simon-Kotchou/ssast-tiny-patch-audioset-16-16",
        num_labels=num_classes,
        max_length=157,
        ignore_mismatched_sizes=True,
    )


def get_ssast_small(num_classes=2):
    return ASTForAudioClassification.from_pretrained(
        "Simon-Kotchou/ssast-small-patch-audioset-16-16",
        num_labels=num_classes,
        max_length=157,
        ignore_mismatched_sizes=True,
    )

def get_ssast_base(num_classes=2):
    return ASTForAudioClassification.from_pretrained(
        "Simon-Kotchou/ssast-base-patch-audioset-16-16",
        num_labels=num_classes,
        max_length=157,
        ignore_mismatched_sizes=True,
    )