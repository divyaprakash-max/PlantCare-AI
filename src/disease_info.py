"""Structured agricultural knowledge base for all 38 PlantVillage classes.

Important Disclaimer:
The symptom descriptions and general management practices contained in this
module are compiled from public agricultural extension references for
educational and preliminary informational purposes only. They do NOT
constitute a certified agricultural diagnosis or chemical treatment
prescription. Users should consult a qualified agronomist or local
agricultural extension office before applying crop protection products.
"""

from __future__ import annotations

from typing import Any

MEDICAL_AGRICULTURAL_DISCLAIMER: str = (
    "General Information Notice: This output is an AI-assisted visual estimate "
    "based on the PlantVillage dataset and is NOT a confirmed agricultural "
    "diagnosis. Always consult a local agricultural extension officer or "
    "certified plant pathologist before making crop treatment decisions."
)

PLANTVILLAGE_CLASSES: list[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

_HEALTHY_MANAGEMENT: list[str] = [
    "Maintain regular scouting of both upper and lower leaf surfaces for early signs of stress or pests.",
    "Follow balanced irrigation and soil fertilization schedules suited to the crop and local climate.",
    "Ensure adequate plant spacing and airflow to keep foliage dry and reduce fungal pressure.",
    "Practice crop rotation and clean tool sanitation between growing seasons.",
]

DISEASE_DATABASE: dict[str, dict[str, Any]] = {
    "Apple___Apple_scab": {
        "crop": "Apple",
        "disease": "Apple Scab",
        "status": "Diseased",
        "pathogen": "Venturia inaequalis (Fungus)",
        "symptoms": [
            "Olive-green to velvety dark brown or black spots on upper and lower leaf surfaces.",
            "Lesions may coalesce, causing leaf distortion, yellowing, and premature leaf drop.",
            "Severe infections can weaken tree vigor and blemish developing fruit.",
        ],
        "management": [
            "Rake and destroy fallen autumn leaves to lower overwintering fungal inoculum.",
            "Prune canopies to improve sunlight penetration and air circulation.",
            "Select scab-resistant apple cultivars when establishing new plantings.",
            "Consult local extension guidelines for timely spring preventative fungicide schedules.",
        ],
        "references": [
            "Cornell Cooperative Extension - Apple Scab Fact Sheet",
            "University of Minnesota Extension - Apple Scab",
        ],
    },
    "Apple___Black_rot": {
        "crop": "Apple",
        "disease": "Black Rot (Frogeye Leaf Spot)",
        "status": "Diseased",
        "pathogen": "Botryosphaeria obtusa (Fungus)",
        "symptoms": [
            "Small purple flecks on leaves that enlarge into tan or brown circular spots with purple borders ('frogeye' appearance).",
            "Heavily spotted leaves often turn yellow and drop prematurely.",
            "Associated with limb cankers and mummified fruit left on the tree.",
        ],
        "management": [
            "Prune out dead wood, fire blight strikes, and branch cankers during dormancy.",
            "Remove and dispose of mummified fruit from trees and orchard floors.",
            "Maintain tree vigor through proper irrigation and balanced nutrition.",
        ],
        "references": [
            "Penn State Extension - Apple Disease: Black Rot",
            "APSnet - Black Rot of Apple",
        ],
    },
    "Apple___Cedar_apple_rust": {
        "crop": "Apple",
        "disease": "Cedar Apple Rust",
        "status": "Diseased",
        "pathogen": "Gymnosporangium juniperi-virginianae (Fungus)",
        "symptoms": [
            "Bright yellow-orange circular spots on the upper leaf surface.",
            "Spots often develop tiny black dots in the center and tube-like spore structures on the underside.",
            "Severe infection can cause early defoliation.",
        ],
        "management": [
            "Plant rust-resistant apple varieties where eastern red cedar is common nearby.",
            "Remove galls from nearby ornamental junipers/cedars before spring spore release if practical.",
            "Follow regional extension guidance for protective sprays during pink-to-petal-fall stages.",
        ],
        "references": [
            "University of Wisconsin-Madison Extension - Cedar Apple Rust",
            "Missouri Botanical Garden - Cedar-Apple Rust",
        ],
    },
    "Apple___healthy": {
        "crop": "Apple",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Uniform green coloration with intact leaf margins and no visible necrotic lesions, mildew, or rust pustules."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["USDA ARS - Apple Crop Management Guidelines"],
    },
    "Blueberry___healthy": {
        "crop": "Blueberry",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Clean, smooth green leaves without blight spots, scorching, or chlorotic mottling."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["Michigan State University Extension - Blueberry Production"],
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "crop": "Cherry (including sour)",
        "disease": "Powdery Mildew",
        "status": "Diseased",
        "pathogen": "Podosphaera clandestina (Fungus)",
        "symptoms": [
            "White to grayish powdery fungal growth on young leaves, often starting on the underside.",
            "Infected leaves may curl upward, pucker, or become stunted.",
            "Favored by warm days, high humidity, and dense foliage.",
        ],
        "management": [
            "Prune trees to open the canopy and reduce interior humidity.",
            "Avoid excessive nitrogen fertilization that promotes overly dense succulent shoots.",
            "Remove heavily infected water sprouts and consult local extension advice for mildew management.",
        ],
        "references": [
            "Washington State University Tree Fruit - Cherry Powdery Mildew",
            "UC IPM - Cherry Powdery Mildew",
        ],
    },
    "Cherry_(including_sour)___healthy": {
        "crop": "Cherry (including sour)",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Healthy green serrated cherry leaves without powdery coating or shot-hole lesions."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["UC IPM - Cherry Pest Management Guidelines"],
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop": "Corn (Maize)",
        "disease": "Cercospora Leaf Spot (Gray Leaf Spot)",
        "status": "Diseased",
        "pathogen": "Cercospora zeae-maydis (Fungus)",
        "symptoms": [
            "Distinctive narrow, rectangular tan-to-gray lesions bounded sharply by parallel leaf veins.",
            "Lesions usually appear first on lower leaves and progress upward under warm, humid weather.",
            "Extensive lesion merging reduces photosynthetic area and can cause stalk lodging.",
        ],
        "management": [
            "Use corn hybrids with high genetic resistance ratings for gray leaf spot.",
            "Rotate away from continuous corn to non-host crops for 1-2 years.",
            "Manage crop residue appropriately to accelerate decomposition of infected debris.",
        ],
        "references": [
            "Purdue University Extension - Gray Leaf Spot of Corn",
            "Crop Protection Network - Gray Leaf Spot",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "crop": "Corn (Maize)",
        "disease": "Common Rust",
        "status": "Diseased",
        "pathogen": "Puccinia sorghi (Fungus)",
        "symptoms": [
            "Small, elongated cinnamon-brown pustules scattered on both upper and lower leaf surfaces.",
            "Pustules rupture the leaf epidermis and release powdery rusty spores; later turn dark brown/black.",
            "Favored by cool-to-moderate temperatures and frequent dew.",
        ],
        "management": [
            "Select resistant corn hybrids as the primary management measure.",
            "Scout fields early, especially in sweet corn or seed production plots.",
            "Consult local agronomic thresholds before considering foliar fungicide applications.",
        ],
        "references": [
            "University of Illinois Extension - Common Rust of Corn",
            "Crop Protection Network - Common Rust of Corn",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop": "Corn (Maize)",
        "disease": "Northern Corn Leaf Blight",
        "status": "Diseased",
        "pathogen": "Exserohilum turcicum (Fungus)",
        "symptoms": [
            "Long, elliptical, cigar-shaped gray-green to tan lesions (often 2.5 to 15 cm long).",
            "Dark olive-gray spore clusters may appear in lesion centers during humid weather.",
            "Lesions can expand rapidly and blight entire leaves during grain fill.",
        ],
        "management": [
            "Plant hybrids with strong partial or race-specific resistance.",
            "Rotate crops with non-host species such as soybeans to lower residue inoculum.",
            "Scout prior to tasseling and consult local extension thresholds if disease pressure is high.",
        ],
        "references": [
            "Iowa State University Extension - Northern Corn Leaf Blight",
            "Crop Protection Network - Northern Corn Leaf Blight",
        ],
    },
    "Corn_(maize)___healthy": {
        "crop": "Corn (Maize)",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Vibrant green parallel-veined corn foliage without cigar-shaped blight lesions, rust pustules, or rectangular spots."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["FAO - Maize Crop Production Guide"],
    },
    "Grape___Black_rot": {
        "crop": "Grape",
        "disease": "Black Rot",
        "status": "Diseased",
        "pathogen": "Guignardia bidwellii (Fungus)",
        "symptoms": [
            "Circular reddish-brown to tan leaf spots surrounded by a dark brown border.",
            "Tiny black pinpoint fruiting bodies (pycnidia) arranged in rings inside older lesions.",
            "Can spread to berries, turning them into hard, shriveled black mummies.",
        ],
        "management": [
            "Remove mummified berries and infected tendrils during dormant pruning.",
            "Train vines and manage canopy foliage to speed leaf drying after rain.",
            "Consult viticulture extension calendars for preventative bloom-period protection.",
        ],
        "references": [
            "Ohio State University Extension - Black Rot of Grapes",
            "Cornell Viticulture - Grape Black Rot",
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "crop": "Grape",
        "disease": "Esca (Black Measles)",
        "status": "Diseased",
        "pathogen": "Complex of wood-inhabiting fungi (Phaeomoniella chlamydospora, Phaeoacremonium spp., Fomitiporia spp.)",
        "symptoms": [
            "Distinctive 'tiger-stripe' pattern on leaves: yellow or reddish-brown interveinal discoloration bordered by green veins.",
            "Scorched or necrotic patches between major veins; dark speckles on berries.",
            "Chronic trunk disease that can occasionally trigger sudden vine decline.",
        ],
        "management": [
            "Avoid pruning during wet weather and sanitize pruning tools between vines.",
            "Protect large pruning wounds and remove dead/severely diseased cordons or trunks.",
            "Reduce vine stress through balanced irrigation and crop load management.",
        ],
        "references": [
            "UC IPM - Esca (Black Measles) of Grape",
            "APS - Grapevine Trunk Diseases",
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop": "Grape",
        "disease": "Leaf Blight (Isariopsis Leaf Spot)",
        "status": "Diseased",
        "pathogen": "Pseudocercospora vitis (formerly Isariopsis clavispora, Fungus)",
        "symptoms": [
            "Irregular dark reddish-brown to dull brown spots on older leaves, often bordered by faint yellowing.",
            "Lesions coalesce into larger scorched patches, causing premature defoliation late in the season.",
        ],
        "management": [
            "Collect and destroy fallen infected leaves to reduce overwintering spores.",
            "Maintain open canopy structure to improve ventilation and lower leaf wetness.",
            "Follow local viticulture extension spray guidance where leaf blight is recurrent.",
        ],
        "references": [
            "PlantVillage / Penn State - Grape Isariopsis Leaf Spot",
            "Clemson Cooperative Extension - Grape Diseases",
        ],
    },
    "Grape___healthy": {
        "crop": "Grape",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Uniformly green lobed grape leaves with no necrotic spotting, tiger-striping, or powdery patches."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["UC IPM - Grape Pest Management Guidelines"],
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop": "Orange (Citrus)",
        "disease": "Huanglongbing (Citrus Greening)",
        "status": "Diseased",
        "pathogen": "Candidatus Liberibacter spp. (Bacterium vectored by Asian citrus psyllid)",
        "symptoms": [
            "Asymmetrical blotchy yellow mottling across the leaf midrib (key distinction from symmetrical nutrient deficiency).",
            "Yellowing shoots, corky leaf veins, twig dieback, and small, lopsided, bitter-tasting fruit.",
        ],
        "management": [
            "Because there is no known field cure, immediately report suspected cases to local agricultural authorities.",
            "Plant only certified pathogen-free nursery stock.",
            "Monitor and manage Asian citrus psyllid vector populations per regional quarantine guidance.",
        ],
        "references": [
            "USDA APHIS - Citrus Greening (Huanglongbing)",
            "UF/IFAS Extension - Huanglongbing (HLB)",
        ],
    },
    "Peach___Bacterial_spot": {
        "crop": "Peach",
        "disease": "Bacterial Spot",
        "status": "Diseased",
        "pathogen": "Xanthomonas arboricola pv. pruni (Bacterium)",
        "symptoms": [
            "Small, angular water-soaked spots turning reddish-purple to dark brown.",
            "Dead centers frequently drop out, leaving a tattered 'shot-hole' appearance.",
            "Severely affected leaves turn yellow and fall early.",
        ],
        "management": [
            "Choose peach cultivars tolerant or resistant to bacterial spot.",
            "Avoid wind-swept sandy sites that cause leaf abrasion and bacterial entry points.",
            "Consult local extension specialists regarding copper/bactericide timing and nutrition balance.",
        ],
        "references": [
            "Clemson Cooperative Extension - Peach Diseases",
            "Penn State Extension - Bacterial Spot of Stone Fruit",
        ],
    },
    "Peach___healthy": {
        "crop": "Peach",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Long, lance-shaped green peach leaves free from shot-hole perforations, curling, or spotting."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["Penn State Extension - Peach Production"],
    },
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "disease": "Bacterial Spot",
        "status": "Diseased",
        "pathogen": "Xanthomonas spp. (Bacterium)",
        "symptoms": [
            "Small, circular-to-irregular water-soaked spots that turn dark brown or black.",
            "Lesions often appear slightly raised on the underside and sunken on the upper leaf surface.",
            "Heavy spotting causes leaf yellowing and significant defoliation, exposing fruit to sunscald.",
        ],
        "management": [
            "Start with certified disease-free seeds and healthy transplants.",
            "Avoid overhead watering and working in fields while foliage is wet.",
            "Rotate away from peppers and tomatoes for 2-3 years and remove crop residue after harvest.",
        ],
        "references": [
            "UF/IFAS Extension - Bacterial Spot of Pepper",
            "Cornell Vegetables - Bacterial Leaf Spot of Pepper",
        ],
    },
    "Pepper,_bell___healthy": {
        "crop": "Bell Pepper",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Glossy, intact green bell pepper leaves without water-soaked spots or chlorosis."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["UC IPM - Peppers Pest Management Guidelines"],
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease": "Early Blight",
        "status": "Diseased",
        "pathogen": "Alternaria solani (Fungus)",
        "symptoms": [
            "Dark brown circular-to-angular leaf spots featuring concentric rings ('target-board' or bullseye pattern).",
            "Usually initiates on older lower leaves and is often bordered by a yellow halo.",
            "Progressive defoliation reduces tuber bulking and yield.",
        ],
        "management": [
            "Use certified disease-free seed tubers and resistant/tolerant potato varieties.",
            "Maintain steady plant nutrition and moisture to prevent stress-induced susceptibility.",
            "Rotate with non-solanaceous crops for at least 2-3 years and destroy volunteer potato plants.",
        ],
        "references": [
            "North Dakota State University Extension - Early Blight in Potato",
            "University of Maine Extension - Potato Early Blight",
        ],
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "disease": "Late Blight",
        "status": "Diseased",
        "pathogen": "Phytophthora infestans (Oomycete / Water Mold)",
        "symptoms": [
            "Large, irregular pale-green to dark brown water-soaked blotches on leaf tips and margins.",
            "White cottony/fuzzy spore growth often visible on the leaf underside in cool, humid conditions.",
            "Spreads extremely rapidly and can collapse foliage within days.",
        ],
        "management": [
            "Act promptly: remove and bag/destroy infected plants or cull piles to halt regional spread.",
            "Use certified blight-free seed tubers and avoid overhead irrigation late in the day.",
            "Monitor regional blight forecasting systems and consult extension specialists immediately.",
        ],
        "references": [
            "USDA ARS / USAblight - Late Blight Information",
            "Cornell University - Potato Late Blight Management",
        ],
    },
    "Potato___healthy": {
        "crop": "Potato",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Deep green, turgid potato leaflets without concentric blight rings or water-soaked blotches."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["FAO - Potato Cultivation Guide"],
    },
    "Raspberry___healthy": {
        "crop": "Raspberry",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Clean green compound raspberry leaves without rust pustules, mosaic mottling, or scorched margins."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["Cornell Berry Diagnostic Tool"],
    },
    "Soybean___healthy": {
        "crop": "Soybean",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Uniformly green trifoliate soybean leaves free from pustules, sudden-death interveinal chlorosis, or blight."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["Crop Protection Network - Soybean Disease Resources"],
    },
    "Squash___Powdery_mildew": {
        "crop": "Squash",
        "disease": "Powdery Mildew",
        "status": "Diseased",
        "pathogen": "Podosphaera xanthii / Erysiphe cichoracearum (Fungi)",
        "symptoms": [
            "Powdery white to talcum-like circular patches on upper and lower leaf surfaces and petioles.",
            "Patches expand to coat entire leaves, leading to yellowing, drying, and premature leaf death.",
        ],
        "management": [
            "Select powdery mildew-resistant squash cultivars.",
            "Provide full sun and wide plant spacing to reduce humidity around lower foliage.",
            "Remove heavily coated older leaves and consult local extension advice for preventative options.",
        ],
        "references": [
            "Cornell Vegetables - Powdery Mildew of Cucurbits",
            "University of Minnesota Extension - Powdery Mildew on Cucurbits",
        ],
    },
    "Strawberry___Leaf_scorch": {
        "crop": "Strawberry",
        "disease": "Leaf Scorch",
        "status": "Diseased",
        "pathogen": "Diplocarpon earlianum (Fungus)",
        "symptoms": [
            "Numerous small, irregular dark purple-to-reddish blotches across the upper leaf surface (without white centers).",
            "Spots merge so leaves appear reddish-brown and 'scorched', curling upward and drying out.",
        ],
        "management": [
            "Plant resistant strawberry cultivars using certified disease-free runner plants.",
            "Renovate matted rows after harvest and remove old infected foliage.",
            "Use drip irrigation rather than overhead sprinklers to keep leaves dry.",
        ],
        "references": [
            "University of Minnesota Extension - Strawberry Leaf Scorch",
            "Ohio State University Extension - Strawberry Leaf Diseases",
        ],
    },
    "Strawberry___healthy": {
        "crop": "Strawberry",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Bright green trifoliate strawberry leaves with crisp serrated edges and no purplish blotches."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["UC IPM - Strawberry Pest Management Guidelines"],
    },
    "Tomato___Bacterial_spot": {
        "crop": "Tomato",
        "disease": "Bacterial Spot",
        "status": "Diseased",
        "pathogen": "Xanthomonas perforans / X. euvesicatoria / X. vesicatoria / X. gardneri (Bacteria)",
        "symptoms": [
            "Small, dark brown-to-black greasy spots (1-3 mm) scattered across leaves, sometimes surrounded by yellow halos.",
            "Spots can merge into blighted patches, causing leaves to turn yellow and drop.",
        ],
        "management": [
            "Use certified pathogen-free seeds and inspect transplants before planting.",
            "Water at soil level using drip irrigation and avoid handling plants when wet.",
            "Rotate out of tomatoes and peppers for 2-3 years and sanitize stakes and cages.",
        ],
        "references": [
            "UF/IFAS Extension - Bacterial Spot of Tomato",
            "Clemson HGIC - Tomato Diseases & Disorders",
        ],
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "disease": "Early Blight",
        "status": "Diseased",
        "pathogen": "Alternaria linariae / Alternaria solani (Fungus)",
        "symptoms": [
            "Dark brown lesions with distinctive concentric rings ('bullseye' pattern) surrounded by yellowing tissue.",
            "Typically begins on the oldest lower leaves and progresses upward during warm, humid weather.",
        ],
        "management": [
            "Mulch soil beneath plants to reduce rain-splash of fungal spores onto lower leaves.",
            "Prune lower branches, stake plants for airflow, and water at the base of plants.",
            "Practice 3-year crop rotation and remove infected debris at season's end.",
        ],
        "references": [
            "Cornell Vegetables - Early Blight of Tomato",
            "University of Wisconsin Extension - Early Blight",
        ],
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "disease": "Late Blight",
        "status": "Diseased",
        "pathogen": "Phytophthora infestans (Oomycete / Water Mold)",
        "symptoms": [
            "Large, irregular greenish-black water-soaked leaf blotches that rapidly turn brown and papery.",
            "Fine white fuzzy mold often forms on the underside edges in cool, moist conditions.",
            "Can spread swiftly to stems and fruit, destroying crops rapidly.",
        ],
        "management": [
            "Remove and bag infected foliage or plants promptly to reduce spore dispersal to neighboring crops.",
            "Select late-blight-resistant tomato cultivars and ensure wide spacing with drip irrigation.",
            "Consult local extension alerts for timely preventative management during cool wet spells.",
        ],
        "references": [
            "USAblight - Tomato Late Blight",
            "University of Maryland Extension - Late Blight of Tomato",
        ],
    },
    "Tomato___Leaf_Mold": {
        "crop": "Tomato",
        "disease": "Leaf Mold",
        "status": "Diseased",
        "pathogen": "Passalora fulva (formerly Fulvia fulva / Cladosporium fulvum, Fungus)",
        "symptoms": [
            "Pale green-to-yellow diffuse spots on the upper leaf surface.",
            "Corresponding olive-green to velvety brownish-purple fungal growth on the underside of the leaf.",
            "Especially common in high-humidity greenhouses and high tunnels.",
        ],
        "management": [
            "Ventilate greenhouses/tunnels aggressively to keep relative humidity below 85%.",
            "Space and prune plants for maximum air movement and avoid wetting foliage.",
            "Use resistant tomato varieties and thoroughly clean greenhouse structures between crops.",
        ],
        "references": [
            "University of Minnesota Extension - Tomato Leaf Mold",
            "Cornell Vegetables - Tomato Leaf Mold",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato",
        "disease": "Septoria Leaf Spot",
        "status": "Diseased",
        "pathogen": "Septoria lycopersici (Fungus)",
        "symptoms": [
            "Numerous small (2-4 mm) circular spots with dark brown margins and tan-to-gray centers.",
            "Tiny black pinpoint dots (pycnidia) are often visible in the gray centers with magnification.",
            "Starts on lower foliage after fruit set and causes progressive upward defoliation.",
        ],
        "management": [
            "Remove infected lower leaves early and mulch soil to prevent rain-splash spread.",
            "Avoid overhead watering and do not compost diseased tomato vines.",
            "Rotate away from solanaceous crops and control solanaceous weeds like nightshade.",
        ],
        "references": [
            "Missouri Botanical Garden - Septoria Leaf Spot of Tomato",
            "University of Wisconsin Extension - Septoria Leaf Spot",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop": "Tomato",
        "disease": "Two-Spotted Spider Mite Infestation",
        "status": "Diseased",
        "pathogen": "Tetranychus urticae (Arachnid Pest)",
        "symptoms": [
            "Fine yellow or pale-white stippling (pinpoint speckling) on upper leaf surfaces.",
            "Leaves bronze, dry out, and may show delicate silken webbing on undersides and shoots.",
            "Thrives in hot, dry, dusty conditions.",
        ],
        "management": [
            "Inspect leaf undersides with a hand lens to confirm mites and webbing.",
            "Avoid water stress and dusty foliage; strong water sprays can dislodge mites on garden plants.",
            "Conserve natural predatory mites and avoid unnecessary broad-spectrum insecticides that worsen outbreaks.",
        ],
        "references": [
            "UC IPM - Tomato Spider Mites",
            "University of Florida Featured Creatures - Twospotted Spider Mite",
        ],
    },
    "Tomato___Target_Spot": {
        "crop": "Tomato",
        "disease": "Target Spot",
        "status": "Diseased",
        "pathogen": "Corynespora cassiicola (Fungus)",
        "symptoms": [
            "Small pinpoint brown spots that enlarge into circular brown lesions with subtle concentric rings and yellow halos.",
            "Lesion centers may crack or drop out; severe cases cause heavy lower-canopy defoliation.",
        ],
        "management": [
            "Improve airflow through proper spacing, staking, and lower-leaf pruning.",
            "Avoid overhead irrigation and remove crop debris thoroughly after harvest.",
            "Follow local agricultural extension rotation and preventative management guidance.",
        ],
        "references": [
            "UF/IFAS Extension - Target Spot of Tomato",
            "NC State Extension - Target Spot of Tomato",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato",
        "disease": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "status": "Diseased",
        "pathogen": "Begomovirus (transmitted by silverleaf whitefly, Bemisia tabaci)",
        "symptoms": [
            "Upward cupping and curling of young leaves with yellow (chlorotic) leaf margins.",
            "Severely stunted plant growth, bushy appearance, and flower drop reducing fruit set.",
        ],
        "management": [
            "Plant TYLCV-resistant tomato varieties where whiteflies are prevalent.",
            "Use fine insect-exclusion netting on seedling nurseries and reflective mulches in the field.",
            "Rogue out early infected plants carefully and manage whitefly populations per extension advice.",
        ],
        "references": [
            "UF/IFAS Extension - Tomato Yellow Leaf Curl Virus",
            "UC IPM - Tomato Yellow Leaf Curl",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop": "Tomato",
        "disease": "Tomato Mosaic Virus (ToMV)",
        "status": "Diseased",
        "pathogen": "Tobamovirus (Mechanically transmitted virus)",
        "symptoms": [
            "Light and dark green mottled or mosaic coloration across leaves.",
            "Leaf malformation, blistering, or narrow 'fernleaf' distortion and stunted plant growth.",
        ],
        "management": [
            "Use ToMV-resistant tomato cultivars and certified virus-free seed.",
            "Wash hands thoroughly with soap and sanitize pruning shears between plants (virus spreads easily by contact).",
            "Remove and destroy infected plants without composting, and control weeds around growing areas.",
        ],
        "references": [
            "University of Minnesota Extension - Tomato Viruses",
            "Cornell Vegetables - Tomato Mosaic Virus",
        ],
    },
    "Tomato___healthy": {
        "crop": "Tomato",
        "disease": "Healthy",
        "status": "Healthy",
        "pathogen": "None detected",
        "symptoms": [
            "Deep green, well-formed tomato leaves free from blight rings, mosaic mottling, curling, or stippling."
        ],
        "management": _HEALTHY_MANAGEMENT,
        "references": ["UC IPM - Tomato Pest Management Guidelines"],
    },
}


def parse_class_label(raw_label: str) -> tuple[str, str, bool]:
    """Parse a PlantVillage folder label into (crop_name, condition_name, is_healthy)."""
    if raw_label in DISEASE_DATABASE:
        entry = DISEASE_DATABASE[raw_label]
        return entry["crop"], entry["disease"], entry["status"] == "Healthy"

    if "___" in raw_label:
        crop_raw, cond_raw = raw_label.split("___", 1)
    else:
        crop_raw, cond_raw = "Unknown Crop", raw_label

    crop = crop_raw.replace("_", " ").replace(",", ", ").replace("  ", " ").strip()
    condition = cond_raw.replace("_", " ").strip()
    is_healthy = "healthy" in condition.lower()
    return crop, condition, is_healthy


def get_disease_info(raw_label: str) -> dict[str, Any]:
    """Retrieve structured disease metadata, symptoms, and management guidance."""
    if raw_label in DISEASE_DATABASE:
        info = dict(DISEASE_DATABASE[raw_label])
        info["raw_label"] = raw_label
        info["disclaimer"] = MEDICAL_AGRICULTURAL_DISCLAIMER
        return info

    crop, condition, is_healthy = parse_class_label(raw_label)
    return {
        "raw_label": raw_label,
        "crop": crop,
        "disease": condition,
        "status": "Healthy" if is_healthy else "Diseased",
        "pathogen": "Not catalogued in local knowledge base",
        "symptoms": [
            "Detailed symptom documentation is not catalogued for this class label."
        ],
        "management": [
            "Consult a local agricultural extension officer or university plant clinic for verified guidance."
        ],
        "references": [
            "Mohanty et al. (2016), Frontiers in Plant Science - PlantVillage Dataset"
        ],
        "disclaimer": MEDICAL_AGRICULTURAL_DISCLAIMER,
    }


def get_supported_crops(class_names: list[str] | None = None) -> list[str]:
    """Return sorted list of unique crop names supported by the given class list."""
    labels = class_names if class_names is not None else PLANTVILLAGE_CLASSES
    crops = {parse_class_label(lbl)[0] for lbl in labels}
    return sorted(crops)
