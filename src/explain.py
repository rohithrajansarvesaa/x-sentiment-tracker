from typing import List, Tuple

import numpy as np


def explain_prediction(text_vector, vectorizer, model, top_n: int = 5) -> Tuple[str, List[Tuple[str, float]], List[Tuple[str, float]]]:
    """Explain a prediction by returning the predicted class and the top supporting
    and opposing tokens with contribution scores.

    Returns: (predicted_label, top_supporting, top_opposing)
    where each top_* is list of (token, contribution)
    """
    feature_names = vectorizer.get_feature_names_out()
    # Ensure vector is in sparse or dense format
    if hasattr(text_vector, "toarray"):
        vec = text_vector.toarray()[0]
    else:
        vec = np.array(text_vector).ravel()

    # For multiclass LogisticRegression, coef_ shape is (n_classes, n_features)
    classes = model.classes_
    if hasattr(model, "coef_"):
        coefs = model.coef_
    else:
        # cannot explain non-linear models reliably here
        return (str(model.predict([vec])[0]), [], [])

    pred_idx = int(model.predict(text_vector)[0] == classes[0])
    # For safety, compute decision contribution per class and pick predicted class
    probs = None
    try:
        probs = model.predict_proba(text_vector)[0]
        pred_class = classes[np.argmax(probs)]
        pred_idx = int(np.argmax(probs))
    except Exception:
        pred_class = str(model.predict(text_vector)[0])

    # Contribution per feature for predicted class
    contrib = coefs[pred_idx] * vec

    # Get top positive contributions (supporting prediction) and top negative (opposing)
    idxs = np.where(vec > 0)[0]
    contrib_nonzero = [(feature_names[i], contrib[i]) for i in idxs]
    contrib_nonzero_sorted = sorted(contrib_nonzero, key=lambda x: x[1], reverse=True)

    top_supporting = contrib_nonzero_sorted[:top_n]
    top_opposing = sorted(contrib_nonzero_sorted, key=lambda x: x[1])[:top_n]

    return pred_class, top_supporting, top_opposing
