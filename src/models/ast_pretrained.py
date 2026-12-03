from transformers import ASTForAudioClassification


def get_ast_pretrained(num_classes=2):
    model = ASTForAudioClassification.from_pretrained(
        "MIT/ast-finetuned-audioset-10-10-0.4593",
        num_labels=num_classes,
        max_length=157,
        ignore_mismatched_sizes=True,
    )
    return model