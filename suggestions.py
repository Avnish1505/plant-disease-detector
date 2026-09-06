def get_suggestion(disease_name):
    # Keys must match label_map.json's class names exactly, since that is
    # what predict_disease.py looks up by (see predict_disease.load_class_names).
    suggestions = {
        "Tomato___Early_blight": (
            "Early blight detected. Remove and destroy affected lower leaves, "
            "apply a fungicide labeled for early blight (e.g. chlorothalonil), "
            "rotate tomato crops each season, and avoid wetting the foliage "
            "when watering."
        ),
        "Tomato___Healthy": (
            "No signs of disease detected. Keep monitoring regularly and "
            "maintain balanced watering and nutrition."
        ),
        "Tomato___Leaf_Mold": (
            "Leaf mold detected. Improve air circulation around the plant, "
            "reduce humidity, avoid overhead watering, and apply a fungicide "
            "labeled for leaf mold if the infection continues to spread."
        ),
    }
    return suggestions.get(
        disease_name,
        f"No care suggestion is available for '{disease_name}'. This class "
        "is not covered by suggestions.py yet -- treat this result with "
        "caution and consult an agronomist before acting on it.",
    )
