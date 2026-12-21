"""Domain metadata for the 6 soil types in the dataset."""

SOIL_INFO = {
    "Alluvial soil": {
        "display_name": "Alluvial Soil",
        "color": "Light grey to tan-brown",
        "texture": "Fine silt to sandy-silt; loose and porous",
        "fertility": "Very high (rich in potash and lime, generally low in nitrogen)",
        "drainage": "Good drainage with balanced moisture retention",
        "suitable_crops": ["Rice", "Wheat", "Sugarcane", "Cotton", "Maize", "Pulses"],
        "summary": (
            "Deposited by rivers and streams along floodplains and deltas. "
            "Highly fertile and easy to cultivate across a wide range of crops."
        ),
        "hex_accent": "#b89566",
    },
    "Clayey soils": {
        "display_name": "Clayey Soil",
        "color": "Greyish-brown to dark brown",
        "texture": "Very fine particles; sticky when wet, hard and cracked when dry",
        "fertility": "High nutrient retention (holds minerals well)",
        "drainage": "Poor drainage; high water-holding capacity",
        "suitable_crops": ["Rice (Paddy)", "Wheat", "Cotton", "Soybean", "Cabbage", "Broccoli"],
        "summary": (
            "Dense, heavy soil dominated by fine clay particles. Slow to drain and warm up, "
            "so adding organic matter improves aeration and workability."
        ),
        "hex_accent": "#7e6e5d",
    },
    "Laterite soil": {
        "display_name": "Laterite Soil",
        "color": "Brick-red to rusty reddish-brown",
        "texture": "Coarse, porous, iron-rich, often gravelly or crusty when dry",
        "fertility": "Low to moderate (leached of silica and lime; needs organic fertilizer)",
        "drainage": "Rapid drainage",
        "suitable_crops": ["Tea", "Coffee", "Rubber", "Cashew", "Coconut", "Tapioca"],
        "summary": (
            "Formed in hot, wet tropical regions with intense weathering. Rich in iron and "
            "aluminum oxides giving its distinctive reddish color; responds well to manuring."
        ),
        "hex_accent": "#a54a32",
    },
    "Loamy soil": {
        "display_name": "Loamy Soil",
        "color": "Rich dark brown to earthy brown",
        "texture": "Balanced blend of sand, silt, and clay; crumbly and soft",
        "fertility": "Very high (ideal balance of nutrients and organic matter)",
        "drainage": "Optimal — drains excess water while staying moist",
        "suitable_crops": ["Tomatoes", "Wheat", "Sugarcane", "Vegetables", "Fruits", "Pulses"],
        "summary": (
            "Widely considered the ideal agricultural and garden soil. Combines good aeration, "
            "strong moisture retention, and easy root penetration."
        ),
        "hex_accent": "#664331",
    },
    "Sandy loam": {
        "display_name": "Sandy Loam",
        "color": "Warm yellowish-brown to golden tan",
        "texture": "Mostly sand mixed with enough silt and clay to lightly bind",
        "fertility": "Moderate (needs regular compost and balanced fertilization)",
        "drainage": "Fast to moderate drainage; warms up quickly in spring",
        "suitable_crops": ["Carrots", "Potatoes", "Peanuts", "Melons", "Lettuce", "Strawberries"],
        "summary": (
            "Gritty yet more cohesive and fertile than pure sand. Easy to till and well suited "
            "for root crops and plants that dislike waterlogged soil."
        ),
        "hex_accent": "#a87846",
    },
    "Sandy soil": {
        "display_name": "Sandy Soil",
        "color": "Pale tan, buff, or light golden brown",
        "texture": "Coarse, gritty, loose grains that fall apart easily",
        "fertility": "Low (nutrients leach quickly with watering)",
        "drainage": "Very rapid drainage; low water retention",
        "suitable_crops": ["Cactus", "Millet", "Watermelon", "Groundnut", "Lavender", "Coconut"],
        "summary": (
            "Composed primarily of large mineral particles with wide air spaces. Excellent "
            "aeration and root drainage, though it benefits from frequent watering and organic mulch."
        ),
        "hex_accent": "#bfa06b",
    },
}


def get_soil_info(label: str) -> dict:
    """Return metadata dict for a predicted soil class label."""
    if label in SOIL_INFO:
        return SOIL_INFO[label]
    return {
        "display_name": label,
        "color": "N/A",
        "texture": "N/A",
        "fertility": "N/A",
        "drainage": "N/A",
        "suitable_crops": [],
        "summary": "No additional metadata available for this soil class.",
        "hex_accent": "#888888",
    }
