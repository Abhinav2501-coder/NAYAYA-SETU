"""Build config/labels_master.yaml and config/prompts.yaml from the exact 135 Nyaya Setu Excel rows."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"

# Exact 135 rows from user's attached workbook (Labels sheet, rows 2..136)
# Tuple format: (label, domain, group, desc, data_status, dataset, link, keywords, photo_ok, note, model_class)
RAW_ROWS = [
    # DISTRICT - ROADS & TRANSPORT
    ("pothole", "District", "Roads & Transport", "Pothole on road", "Ready", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "pothole India", "Haan", "", "pothole"),
    ("road_crack", "District", "Roads & Transport", "Cracks on road surface", "Ready", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "road crack India", "Haan", "", "road_crack"),
    ("road_cave_in", "District", "Roads & Transport", "Road cave-in / sinkhole", "Partial", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "road cave in India", "Haan", "", "road_cave_in"),
    ("broken_speed_breaker", "District", "Roads & Transport", "Broken or missing speed breaker", "Auto-download", "download.py (web images)", "", "broken speed breaker India", "Haan", "", "broken_speed_breaker"),
    ("damaged_footpath", "District", "Roads & Transport", "Broken footpath / damaged paving", "Partial", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "damaged footpath India", "Haan", "", "damaged_footpath"),
    ("damaged_divider", "District", "Roads & Transport", "Damaged or missing road divider", "Auto-download", "download.py (web images)", "", "damaged divider India", "Haan", "", "damaged_divider"),
    ("broken_crash_barrier", "District", "Roads & Transport", "Broken crash barrier on highway/bridge", "Auto-download", "download.py (web images)", "", "broken crash barrier India", "Haan", "", "broken_crash_barrier"),
    ("damaged_bridge", "District", "Roads & Transport", "Cracked bridge / damaged culvert", "Auto-download", "download.py (web images)", "", "damaged bridge India", "Haan", "", "damaged_bridge"),
    ("faded_road_marking", "District", "Roads & Transport", "Faded zebra crossing or lane markings", "Auto-download", "download.py (web images)", "", "faded road marking India", "Haan", "", "faded_road_marking"),
    ("damaged_signboard", "District", "Roads & Transport", "Fallen, bent or missing road sign", "Ready", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "damaged signboard India", "Haan", "", "damaged_signboard"),
    ("signal_not_working", "District", "Roads & Transport", "Traffic signal off or damaged", "Auto-download", "download.py (web images)", "", "signal not working India", "Mushkil", "Ek photo me band signal pakka nahi hota", "signal_not_working"),
    ("damaged_bus_stop", "District", "Roads & Transport", "Broken or blocked bus stop", "Auto-download", "download.py (web images)", "", "damaged bus stop India", "Haan", "", "damaged_bus_stop"),
    ("illegal_parking", "District", "Roads & Transport", "Vehicles parked on footpath", "Ready", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "illegal parking India", "Mushkil", '"Illegal" jagah par depend karta hai', "illegal_parking"),
    ("abandoned_vehicle", "District", "Roads & Transport", "Abandoned or burnt vehicle on road", "Partial", "India Driving Dataset", "https://arxiv.org/abs/1811.10200", "abandoned vehicle India", "Haan", "", "abandoned_vehicle"),
    ("open_road_work", "District", "Roads & Transport", "Dug-up road / open trench left unfinished", "Auto-download", "download.py (web images)", "", "open road work India", "Haan", "", "open_road_work"),
    ("construction_debris", "District", "Roads & Transport", "Sand, bricks, debris dumped on road", "Partial", "TACO litter", "https://arxiv.org/abs/2003.06975", "construction debris India", "Haan", "", "construction_debris"),
    # DISTRICT - WATER & DRAINAGE
    ("blocked_drain", "District", "Water & Drainage", "Blocked or choked drain", "Partial", "Drain (Roboflow search)", "https://universe.roboflow.com/search?q=class%3Adrain", "blocked drain India", "Haan", "", "blocked_drain"),
    ("overflowing_drain", "District", "Water & Drainage", "Overflowing drain / sewage on road", "Partial", "Drain (Roboflow search)", "https://universe.roboflow.com/search?q=class%3Adrain", "overflowing drain India", "Haan", "", "overflowing_drain"),
    ("open_manhole", "District", "Water & Drainage", "Open or broken manhole cover", "Partial", "Manhole cover (Roboflow)", "https://universe.roboflow.com/manhole-cover/manhole-cover-p60yt", "open manhole India", "Haan", "", "open_manhole"),
    ("missing_drain_cover", "District", "Water & Drainage", "Broken or missing drain grating", "Partial", "Manhole cover (Roboflow)", "https://universe.roboflow.com/manhole-cover/manhole-cover-p60yt", "missing drain cover India", "Haan", "", "missing_drain_cover"),
    ("waterlogging", "District", "Water & Drainage", "Waterlogged road or underpass", "Ready", "Water logging (Roboflow)", "https://universe.roboflow.com/water-logging/water-logging", "waterlogging India", "Haan", "", "waterlogging"),
    ("choked_nullah", "District", "Water & Drainage", "Nullah/canal full of plastic and silt", "Partial", "TACO litter", "https://arxiv.org/abs/2003.06975", "choked nullah India", "Haan", "", "choked_nullah"),
    ("polluted_waterbody", "District", "Water & Drainage", "Algae-covered or polluted lake/pond", "Auto-download", "download.py (web images)", "", "polluted waterbody India", "Haan", "", "polluted_waterbody"),
    ("sewage_into_waterbody", "District", "Water & Drainage", "Sewage flowing into river/lake", "Auto-download", "download.py (web images)", "", "sewage into waterbody India", "Haan", "", "sewage_into_waterbody"),
    ("pipeline_leak", "District", "Water & Drainage", "Burst or leaking water pipeline", "Auto-download", "download.py (web images)", "", "pipeline leak India", "Haan", "", "water_leak"),
    ("broken_public_tap", "District", "Water & Drainage", "Broken public tap or hand pump", "Auto-download", "download.py (web images)", "", "broken public tap India", "Haan", "", "broken_public_tap"),
    ("damaged_water_tank", "District", "Water & Drainage", "Cracked, leaking or open water tank", "Auto-download", "download.py (web images)", "", "damaged water tank India", "Haan", "", "damaged_water_tank"),
    ("illegal_water_connection", "District", "Water & Drainage", "Tampered pipe / illegal tapping", "Auto-download", "download.py (web images)", "", "illegal water connection India", "Mushkil", '"Illegal" officer tay karega', "illegal_water_connection"),
    ("dry_tap", "District", "Water & Drainage", "Dry public tap with empty pots", "Auto-download", "download.py (web images)", "", "dry tap India", "Mushkil", "Khali tap photo se pakka nahi hota", "dry_tap"),
    ("dirty_tap_water", "District", "Water & Drainage", "Discoloured or contaminated tap water", "Auto-download", "download.py (web images)", "", "dirty tap water India", "Mushkil", "Lighting se galti ho sakti hai", "dirty_tap_water"),
    # DISTRICT - SANITATION & HEALTH
    ("garbage_pile", "District", "Sanitation & Health", "Garbage pile / open dumping", "Ready", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "garbage pile India", "Haan", "", "garbage_pile"),
    ("overflowing_bin", "District", "Sanitation & Health", "Overflowing garbage bin", "Partial", "Overflowing bins (Roboflow search)", "https://universe.roboflow.com/search?q=class%3Aoverflowing+waste+bins", "overflowing bin India", "Haan", "", "overflowing_bin"),
    ("garbage_burning", "District", "Sanitation & Health", "Burning garbage or plastic", "Auto-download", "download.py (web images)", "", "garbage burning India", "Haan", "", "garbage_burning"),
    ("dirty_public_toilet", "District", "Sanitation & Health", "Dirty or broken public toilet", "Auto-download", "download.py (web images)", "", "dirty public toilet India", "Haan", "", "dirty_toilet"),
    ("overflowing_septic", "District", "Sanitation & Health", "Overflowing septic tank", "Auto-download", "download.py (web images)", "", "overflowing septic India", "Haan", "", "overflowing_septic"),
    ("dead_animal", "District", "Sanitation & Health", "Dead animal on road", "Ready", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "dead animal India", "Haan", "", "dead_animal"),
    ("biomedical_waste", "District", "Sanitation & Health", "Syringes, gloves, medical waste dumped", "Auto-download", "download.py (web images)", "", "biomedical waste India", "Haan", "", "biomedical_waste"),
    ("e_waste", "District", "Sanitation & Health", "Electronic waste dumped in open", "Auto-download", "download.py (web images)", "", "e waste India", "Haan", "", "e_waste"),
    ("stagnant_water", "District", "Sanitation & Health", "Stagnant water / mosquito breeding spot", "Ready", "Stagnant water and wet surface", "https://data.mendeley.com/datasets/y6zyrnxbfm/4", "stagnant water India", "Haan", "", "stagnant_water"),
    # DISTRICT - ELECTRICITY
    ("streetlight_not_working", "District", "Electricity", "Streetlight off at night", "Auto-download", "download.py (web images)", "", "streetlight not working India", "Mushkil", "Photo ka time bhi chahiye", "light_off_night"),
    ("streetlight_on_daytime", "District", "Electricity", "Streetlight on during the day", "Auto-download", "download.py (web images)", "", "streetlight on daytime India", "Mushkil", "Photo ka time bhi chahiye", "streetlight_on_daytime"),
    ("fallen_pole", "District", "Electricity", "Fallen or leaning electric pole", "Ready", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "fallen pole India", "Haan", "", "fallen_pole"),
    ("exposed_wires", "District", "Electricity", "Hanging, exposed or broken wires", "Ready", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "exposed wires India", "Haan", "", "exposed_wiring"),
    ("wires_touching_trees", "District", "Electricity", "Electric wires touching trees", "Partial", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "wires touching trees India", "Haan", "", "wires_touching_trees"),
    ("damaged_transformer", "District", "Electricity", "Damaged transformer / open enclosure", "Ready", "Electric Pole Damages (Roboflow)", "https://universe.roboflow.com/infosys-uyzkr/electric-pole-damages", "damaged transformer India", "Haan", "", "damaged_transformer"),
    ("burnt_meter_box", "District", "Electricity", "Sparking or burnt meter / junction box", "Auto-download", "download.py (web images)", "", "burnt meter box India", "Haan", "", "burnt_meter_box"),
    ("illegal_power_hook", "District", "Electricity", "Illegal hooking on electric pole", "Auto-download", "download.py (web images)", "", "illegal power hook India", "Mushkil", '"Illegal" officer tay karega', "illegal_power_hook"),
    # DISTRICT - BUILDINGS & PUBLIC PROPERTY
    ("dangerous_building", "District", "Buildings & Public Property", "Cracked, leaning or dilapidated building", "Partial", "BD3 building defects", "https://github.com/Praveenkottari/BD3-Dataset", "dangerous building India", "Haan", "", "dangerous_building"),
    ("collapsed_wall", "District", "Buildings & Public Property", "Collapsed compound wall", "Partial", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "collapsed wall India", "Haan", "", "collapsed_wall"),
    ("damaged_school_building", "District", "Buildings & Public Property", "Damaged school / anganwadi building", "Partial", "BD3 building defects", "https://github.com/Praveenkottari/BD3-Dataset", "damaged school building India", "Haan", "", "damaged_school_building"),
    ("damaged_park_equipment", "District", "Buildings & Public Property", "Broken benches, swings, gym equipment", "Partial", "Furniture defect (Roboflow)", "https://universe.roboflow.com/furniture-detection/furniture-defect-detection-pqsm0", "damaged park equipment India", "Haan", "", "damaged_park_equipment"),
    ("vandalised_property", "District", "Buildings & Public Property", "Vandalised statue or public property", "Ready", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "vandalised property India", "Haan", "", "vandalised_property"),
    ("illegal_posters", "District", "Buildings & Public Property", "Posters / graffiti on public walls", "Partial", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "illegal posters India", "Haan", "", "illegal_posters"),
    ("damaged_crematorium", "District", "Buildings & Public Property", "Damaged cemetery or crematorium", "Auto-download", "download.py (web images)", "", "damaged crematorium India", "Haan", "", "damaged_crematorium"),
    # DISTRICT - ENCROACHMENT & ILLEGAL ACTIVITY
    ("footpath_encroachment", "District", "Encroachment & Illegal Activity", "Hawkers / shops blocking footpath", "Auto-download", "download.py (web images)", "", "footpath encroachment India", "Haan", "", "footpath_encroachment"),
    ("illegal_hoarding", "District", "Encroachment & Illegal Activity", "Illegal hoardings and banners", "Auto-download", "download.py (web images)", "", "illegal hoarding India", "Mushkil", '"Illegal" officer tay karega', "illegal_hoarding"),
    ("illegal_construction", "District", "Encroachment & Illegal Activity", "Unauthorised construction on public land", "Auto-download", "download.py (web images)", "", "illegal construction India", "Mushkil", '"Illegal" officer tay karega', "illegal_construction"),
    ("lake_encroachment", "District", "Encroachment & Illegal Activity", "Encroachment on lake / nullah", "Auto-download", "download.py (web images)", "", "lake encroachment India", "Haan", "", "lake_encroachment"),
    ("illegal_sand_mining", "District", "Encroachment & Illegal Activity", "Sand mining pits / trucks at riverbank", "Auto-download", "download.py (web images)", "", "illegal sand mining India", "Mushkil", "Permission photo me nahi dikhti", "illegal_sand_mining"),
    ("illegal_tree_cutting", "District", "Encroachment & Illegal Activity", "Fresh stumps from tree cutting", "Auto-download", "download.py (web images)", "", "illegal tree cutting India", "Mushkil", "Permission photo me nahi dikhti", "illegal_tree_cutting"),
    # DISTRICT - ENVIRONMENT
    ("fallen_tree", "District", "Environment", "Fallen tree or branch", "Ready", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "fallen tree India", "Haan", "", "fallen_tree"),
    ("dangerous_tree", "District", "Environment", "Dry, dead or leaning tree likely to fall", "Auto-download", "download.py (web images)", "", "dangerous tree India", "Haan", "", "dangerous_tree"),
    ("crop_stubble_fire", "District", "Environment", "Crop-stubble or field fire", "Auto-download", "download.py (web images)", "", "crop stubble fire India", "Haan", "", "crop_stubble_fire"),
    ("industrial_pollution", "District", "Environment", "Factory smoke or effluent discharge", "Auto-download", "download.py (web images)", "", "industrial pollution India", "Haan", "", "industrial_pollution"),
    ("construction_dust", "District", "Environment", "Construction site without dust cover", "Auto-download", "download.py (web images)", "", "construction dust India", "Haan", "", "construction_dust"),
    ("open_plot_dumping", "District", "Environment", "Waste dumped on empty plot", "Partial", "TACO litter", "https://arxiv.org/abs/2003.06975", "open plot dumping India", "Haan", "", "garbage_pile"),
    # DISTRICT - ANIMALS
    ("stray_cattle", "District", "Animals", "Stray cattle on road", "Partial", "India Driving Dataset", "https://arxiv.org/abs/1811.10200", "stray cattle India", "Haan", "", "stray_cattle"),
    ("injured_animal", "District", "Animals", "Injured stray animal", "Auto-download", "download.py (web images)", "", "injured animal India", "Haan", "", "injured_animal"),
    ("stray_dog_pack", "District", "Animals", "Dog pack near school / bus stop", "Auto-download", "download.py (web images)", "", "stray dog pack India", "Haan", "", "stray_dog_pack"),
    # DISTRICT - RURAL
    ("damaged_village_road", "District", "Rural", "Damaged village / kuccha road", "Partial", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "damaged village road India", "Haan", "", "damaged_village_road"),
    ("broken_canal", "District", "Rural", "Broken irrigation canal", "Auto-download", "download.py (web images)", "", "broken canal India", "Haan", "", "broken_canal"),
    ("damaged_panchayat_building", "District", "Rural", "Damaged gram panchayat building", "Auto-download", "download.py (web images)", "", "damaged panchayat building India", "Haan", "", "damaged_panchayat_building"),
    ("broken_solar_light", "District", "Rural", "Broken solar streetlight", "Auto-download", "download.py (web images)", "", "broken solar light India", "Haan", "", "broken_solar_light"),
    ("damaged_ration_shop", "District", "Rural", "Damaged ration shop premises", "Auto-download", "download.py (web images)", "", "damaged ration shop India", "Haan", "", "damaged_ration_shop"),
    # DISTRICT - ACCESSIBILITY
    ("no_ramp", "District", "Accessibility", "No ramp at public building", "Auto-download", "download.py (web images)", "", "no ramp India", "Haan", "", "no_ramp"),
    ("broken_tactile_paving", "District", "Accessibility", "Broken tactile paving", "Auto-download", "download.py (web images)", "", "broken tactile paving India", "Haan", "", "broken_tactile_paving"),
    ("blocked_wheelchair_path", "District", "Accessibility", "Footpath blocked for wheelchairs", "Auto-download", "download.py (web images)", "", "blocked wheelchair path India", "Haan", "", "blocked_wheelchair_path"),
    # COLLEGE - HOSTEL
    ("broken_hostel_furniture", "College", "Hostel", "Broken bed, cupboard, door or lock", "Partial", "Furniture defect (Roboflow)", "https://universe.roboflow.com/furniture-detection/furniture-defect-detection-pqsm0", "broken hostel furniture India", "Haan", "", "broken_furniture"),
    ("broken_window", "College", "Hostel", "Broken window pane or mosquito net", "Auto-download", "download.py (web images)", "", "broken window India", "Haan", "", "broken_window"),
    ("damp_wall_mould", "College", "Hostel", "Damp walls, mould, peeling paint", "Partial", "BD3 building defects", "https://github.com/Praveenkottari/BD3-Dataset", "damp wall mould India", "Haan", "", "damp_wall_mould"),
    ("ceiling_leak", "College", "Hostel", "Leaking ceiling or roof", "Partial", "BD3 building defects", "https://github.com/Praveenkottari/BD3-Dataset", "ceiling leak India", "Haan", "", "ceiling_leak"),
    ("broken_fan_light", "College", "Hostel", "Broken fan, light or switchboard", "Auto-download", "download.py (web images)", "", "broken fan light India", "Haan", "", "broken_fan_light"),
    ("exposed_wiring", "College", "Hostel", "Exposed or burnt wiring / sockets", "Auto-download", "download.py (web images)", "", "exposed wiring India", "Haan", "", "exposed_wiring"),
    ("overloaded_socket", "College", "Hostel", "Overloaded extension board", "Auto-download", "download.py (web images)", "", "overloaded socket India", "Haan", "", "overloaded_socket"),
    ("dirty_corridor", "College", "Hostel", "Dirty corridor / garbage in common area", "Partial", "Dirty floor (Roboflow search)", "https://universe.roboflow.com/search?q=class%3Adirty+floor", "dirty corridor India", "Haan", "", "dirty_corridor"),
    ("dirty_water_cooler", "College", "Hostel", "Dirty, rusted or broken water cooler", "Auto-download", "download.py (web images)", "", "dirty water cooler India", "Haan", "", "dirty_water_cooler"),
    ("broken_geyser", "College", "Hostel", "Broken geyser", "Auto-download", "download.py (web images)", "", "broken geyser India", "Mushkil", "Bahar se theek dikh sakta hai", "broken_geyser"),
    ("pest_infestation", "College", "Hostel", "Rats, cockroaches, bedbugs, termites", "Partial", "Pest detection (Kaggle)", "https://www.kaggle.com/datasets/bhavyabhalla2701/pest-detection-dataset", "pest infestation India", "Haan", "", "pest_infestation"),
    # COLLEGE - WASHROOMS
    ("dirty_toilet", "College", "Washrooms", "Dirty or choked toilet", "Auto-download", "download.py (web images)", "", "dirty toilet India", "Haan", "", "dirty_toilet"),
    ("broken_tap_flush", "College", "Washrooms", "Broken tap, flush or shower", "Auto-download", "download.py (web images)", "", "broken tap flush India", "Haan", "", "broken_tap_flush"),
    ("washroom_leak", "College", "Washrooms", "Leaking pipe / wet floor", "Auto-download", "download.py (web images)", "", "washroom leak India", "Haan", "", "water_leak"),
    ("broken_stall_door", "College", "Washrooms", "Missing door or broken lock on stall", "Auto-download", "download.py (web images)", "", "broken stall door India", "Haan", "", "broken_stall_door"),
    ("no_soap", "College", "Washrooms", "Empty or missing soap dispenser", "Auto-download", "download.py (web images)", "", "no soap India", "Haan", "", "no_soap"),
    ("no_water", "College", "Washrooms", "Dry tap / empty tank", "Auto-download", "download.py (web images)", "", "no water India", "Mushkil", "Text se confirm karo", "dry_tap"),
    # COLLEGE - MESS & CANTEEN
    ("contaminated_food", "College", "Mess & Canteen", "Insects or hair in food", "Auto-download", "download.py (web images)", "", "contaminated food India", "Haan", "", "contaminated_food"),
    ("spoiled_food", "College", "Mess & Canteen", "Stale, mouldy or discoloured food", "Partial", "Fresh and stale (Kaggle)", "https://www.kaggle.com/datasets/swoyam2609/fresh-and-stale-classification", "spoiled food India", "Haan", "", "spoiled_food"),
    ("uncovered_food", "College", "Mess & Canteen", "Food left uncovered", "Auto-download", "download.py (web images)", "", "uncovered food India", "Haan", "", "uncovered_food"),
    ("unhygienic_kitchen", "College", "Mess & Canteen", "Dirty kitchen floor or walls", "Auto-download", "download.py (web images)", "", "unhygienic kitchen India", "Haan", "", "unhygienic_kitchen"),
    ("dirty_utensils", "College", "Mess & Canteen", "Dirty plates or utensils", "Auto-download", "download.py (web images)", "", "dirty utensils India", "Haan", "", "dirty_utensils"),
    ("kitchen_garbage", "College", "Mess & Canteen", "Garbage near cooking area", "Auto-download", "download.py (web images)", "", "kitchen garbage India", "Haan", "", "kitchen_garbage"),
    ("dirty_water_container", "College", "Mess & Canteen", "Water stored in dirty container", "Auto-download", "download.py (web images)", "", "dirty water container India", "Haan", "", "dirty_water_container"),
    # COLLEGE - CLASSROOMS
    ("broken_bench", "College", "Classrooms", "Broken bench, desk or chair", "Partial", "Furniture defect (Roboflow)", "https://universe.roboflow.com/furniture-detection/furniture-defect-detection-pqsm0", "broken bench India", "Haan", "", "broken_furniture"),
    ("damaged_board", "College", "Classrooms", "Damaged blackboard / whiteboard", "Auto-download", "download.py (web images)", "", "damaged board India", "Haan", "", "damaged_board"),
    ("projector_not_working", "College", "Classrooms", "Projector or screen not working", "Auto-download", "download.py (web images)", "", "projector not working India", "Mushkil", "Text ke saath use karo", "projector_not_working"),
    ("broken_ac_fan", "College", "Classrooms", "Broken AC or fan in classroom", "Auto-download", "download.py (web images)", "", "broken ac fan India", "Haan", "", "broken_fan_light"),
    ("broken_classroom_door", "College", "Classrooms", "Broken classroom window or door", "Auto-download", "download.py (web images)", "", "broken classroom door India", "Haan", "", "broken_classroom_door"),
    # COLLEGE - LABS
    ("damaged_lab_equipment", "College", "Labs", "Damaged or broken lab equipment", "Auto-download", "download.py (web images)", "", "damaged lab equipment India", "Haan", "", "damaged_lab_equipment"),
    ("lab_exposed_wiring", "College", "Labs", "Exposed wiring at workbench", "Auto-download", "download.py (web images)", "", "lab exposed wiring India", "Haan", "", "exposed_wiring"),
    ("unlabelled_chemicals", "College", "Labs", "Unlabelled or open chemical bottles", "Auto-download", "download.py (web images)", "", "unlabelled chemicals India", "Haan", "", "unlabelled_chemicals"),
    ("missing_safety_gear", "College", "Labs", "No goggles, gloves or first-aid box", "Auto-download", "download.py (web images)", "", "missing safety gear India", "Haan", "", "missing_safety_gear"),
    ("broken_fume_hood", "College", "Labs", "Broken fume hood", "Auto-download", "download.py (web images)", "", "broken fume hood India", "Haan", "", "broken_fume_hood"),
    ("broken_computer", "College", "Labs", "Broken computer or monitor", "Auto-download", "download.py (web images)", "", "broken computer India", "Haan", "", "broken_computer"),
    # COLLEGE - LIBRARY
    ("damaged_books", "College", "Library", "Damaged books", "Auto-download", "download.py (web images)", "", "damaged books India", "Haan", "", "damaged_books"),
    ("library_furniture", "College", "Library", "Broken library furniture", "Partial", "Furniture defect (Roboflow)", "https://universe.roboflow.com/furniture-detection/furniture-defect-detection-pqsm0", "library furniture India", "Haan", "", "broken_furniture"),
    ("library_roof_leak", "College", "Library", "Leaking roof near shelves", "Auto-download", "download.py (web images)", "", "library roof leak India", "Haan", "", "ceiling_leak"),
    # COLLEGE - CAMPUS
    ("campus_garbage", "College", "Campus", "Garbage pile / overflowing bin on campus", "Ready", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "campus garbage India", "Haan", "", "garbage_pile"),
    ("broken_pathway", "College", "Campus", "Broken pathway or stairs", "Partial", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "broken pathway India", "Haan", "", "broken_pathway"),
    ("campus_waterlogging", "College", "Campus", "Waterlogging on campus", "Ready", "Water logging (Roboflow)", "https://universe.roboflow.com/water-logging/water-logging", "campus waterlogging India", "Haan", "", "waterlogging"),
    ("campus_light_not_working", "College", "Campus", "Campus streetlight not working", "Auto-download", "download.py (web images)", "", "campus light not working India", "Mushkil", "Photo ka time bhi chahiye", "light_off_night"),
    ("broken_gate_wall", "College", "Campus", "Broken compound wall or gate", "Partial", "Urban Issues (Kaggle)", "https://www.kaggle.com/datasets/akinduhiman/urban-issues-dataset", "broken gate wall India", "Haan", "", "broken_gate_wall"),
    ("overgrown_vegetation", "College", "Campus", "Overgrown grass or bushes", "Auto-download", "download.py (web images)", "", "overgrown vegetation India", "Haan", "", "overgrown_vegetation"),
    ("campus_fallen_tree", "College", "Campus", "Fallen tree or branch on campus", "Ready", "Urban-Anomaly (Zenodo)", "https://zenodo.org/records/21724346", "campus fallen tree India", "Haan", "", "fallen_tree"),
    # COLLEGE - SPORTS
    ("damaged_court", "College", "Sports", "Damaged court or turf", "Auto-download", "download.py (web images)", "", "damaged court India", "Haan", "", "damaged_court"),
    ("broken_sports_equipment", "College", "Sports", "Broken goalpost, net or equipment", "Auto-download", "download.py (web images)", "", "broken sports equipment India", "Haan", "", "broken_sports_equipment"),
    ("damaged_gym_equipment", "College", "Sports", "Damaged gym equipment", "Auto-download", "download.py (web images)", "", "damaged gym equipment India", "Haan", "", "damaged_gym_equipment"),
    # COLLEGE - SAFETY
    ("expired_extinguisher", "College", "Safety", "Expired or empty fire extinguisher", "Partial", "Fire extinguisher (Roboflow search)", "https://universe.roboflow.com/search?q=class%3Afire-extinguisher", "expired extinguisher India", "Mushkil", "Date padhne ko OCR chahiye", "expired_extinguisher"),
    ("blocked_exit", "College", "Safety", "Blocked emergency exit", "Auto-download", "download.py (web images)", "", "blocked exit India", "Haan", "", "blocked_exit"),
    ("broken_railing", "College", "Safety", "Broken staircase railing", "Auto-download", "download.py (web images)", "", "broken railing India", "Haan", "", "broken_railing"),
    ("unlit_area", "College", "Safety", "Dark / unlit area at night", "Auto-download", "download.py (web images)", "", "unlit area India", "Mushkil", "Photo ka time bhi chahiye", "light_off_night"),
    ("broken_cctv", "College", "Safety", "Broken or non-working CCTV camera", "Auto-download", "download.py (web images)", "", "broken cctv India", "Mushkil", "Bahar se theek dikh sakta hai", "broken_cctv"),
    ("damaged_parking", "College", "Safety", "Damaged parking area", "Auto-download", "download.py (web images)", "", "damaged parking India", "Haan", "", "damaged_parking"),
    # COLLEGE - TRANSPORT
    ("damaged_college_bus", "College", "Transport", "Broken seats or windows in college bus", "Auto-download", "download.py (web images)", "", "damaged college bus India", "Mushkil", "Alag se bus photos chahiye", "damaged_college_bus"),
    ("blocked_bus_bay", "College", "Transport", "Blocked bus bay / unsafe parking", "Auto-download", "download.py (web images)", "", "blocked bus bay India", "Haan", "", "blocked_bus_bay"),
    # COLLEGE - ACCESSIBILITY
    ("no_ramp_or_lift", "College", "Accessibility", "No ramp or lift for differently-abled students", "Auto-download", "download.py (web images)", "", "no ramp or lift India", "Haan", "", "no_ramp"),
    ("broken_lift", "College", "Accessibility", "Broken lift door or buttons", "Auto-download", "download.py (web images)", "", "broken lift India", "Haan", "", "broken_lift"),
]

# Augmentation safety sets
COLOR_SENSITIVE = {
    "dirty_tap_water", "spoiled_food", "damp_wall_mould", "polluted_waterbody",
    "sewage_into_waterbody", "stagnant_water", "garbage_burning", "crop_stubble_fire",
    "industrial_pollution", "construction_dust", "contaminated_food", "dirty_water_cooler",
}
DAYLIGHT_SENSITIVE = {
    "light_off_night", "streetlight_on_daytime", "signal_not_working",
}

# Custom search query expansions per model_class to guarantee rich clean data
EXTRA_QUERIES = {
    "pothole": ["deep pothole asphalt road India", "broken road pothole street"],
    "road_crack": ["asphalt road cracks alligator cracking", "cracked concrete road surface"],
    "road_cave_in": ["road sinkhole collapse street India", "caved in road crater"],
    "broken_speed_breaker": ["damaged concrete speed bump road", "broken speed breaker street"],
    "damaged_footpath": ["broken sidewalk paving tiles India", "damaged pavement footpath"],
    "damaged_divider": ["broken concrete road median divider", "damaged highway divider barrier"],
    "broken_crash_barrier": ["damaged metal highway guardrail crash barrier", "bent road safety railing"],
    "damaged_bridge": ["cracked concrete bridge culvert damage", "broken bridge road collapse"],
    "faded_road_marking": ["faded zebra crossing crosswalk road", "worn out lane markings asphalt"],
    "damaged_signboard": ["bent fallen road traffic sign board", "damaged street sign pole"],
    "signal_not_working": ["broken traffic light pole not working", "damaged traffic signal intersection"],
    "damaged_bus_stop": ["broken damaged bus shelter stop India", "vandalized bus stop roof"],
    "illegal_parking": ["car parked on footpath sidewalk India", "vehicles blocking footpath parking"],
    "abandoned_vehicle": ["abandoned rusted car roadside street", "burnt abandoned vehicle road"],
    "open_road_work": ["dug up road open trench construction India", "unfinished road excavation trench"],
    "construction_debris": ["bricks sand rubble dumped on street road", "construction waste pile roadside"],
    "blocked_drain": ["clogged storm drain full of plastic garbage", "blocked roadside gutter drain India"],
    "overflowing_drain": ["overflowing sewer manhole sewage on road", "open drain overflowing dirty water street"],
    "open_manhole": ["open uncovered manhole road hazard India", "missing manhole cover street hole"],
    "missing_drain_cover": ["broken missing metal drain grate cover", "open storm drain grating missing"],
    "waterlogging": ["flooded waterlogged city street road India", "heavy rain waterlogging cars road"],
    "choked_nullah": ["canal drain full of plastic waste silt India", "polluted choked nala garbage"],
    "polluted_waterbody": ["green algae polluted lake pond water", "dirty plastic polluted pond waterbody"],
    "sewage_into_waterbody": ["dirty sewage drain pipe flowing into river", "wastewater discharge into lake"],
    "water_leak": ["burst water pipe leaking gushing water street", "leaking bathroom pipe wet floor"],
    "broken_public_tap": ["broken leaking street water tap handpump India", "damaged public drinking water tap"],
    "damaged_water_tank": ["cracked leaking rooftop overhead water tank", "broken open plastic water tank"],
    "illegal_water_connection": ["tangled illegal water pipe tapping meter", "tampered water supply pipeline"],
    "dry_tap": ["empty plastic pots queue dry water tap India", "dry faucet no water"],
    "dirty_tap_water": ["brown muddy dirty water glass faucet", "rusty discoloured tap water"],
    "garbage_pile": ["open garbage dump trash pile street India", "heap of roadside waste litter"],
    "overflowing_bin": ["overflowing public dustbin garbage bin street", "full trash can spilling waste"],
    "garbage_burning": ["open burning plastic garbage smoke street India", "trash pile fire thick smoke"],
    "dirty_toilet": ["filthy dirty public toilet bathroom urinal", "unclean choked Indian toilet washroom"],
    "overflowing_septic": ["overflowing septic tank sewage sludge leak", "septic waste spilling ground"],
    "dead_animal": ["dead stray cow dog road carcass", "roadkill dead animal street"],
    "biomedical_waste": ["dumped syringes medical gloves hospital waste", "biohazard biomedical waste open dump"],
    "e_waste": ["dumped old electronics monitors circuit boards pile", "electronic waste e-waste dump"],
    "stagnant_water": ["stagnant dirty puddle mosquito breeding water", "standing murky water ground"],
    "light_off_night": ["dark unlit street road at night no streetlight", "dark alley campus night broken lamp"],
    "streetlight_on_daytime": ["street lamp light glowing during daylight afternoon", "streetlight turned on daytime"],
    "fallen_pole": ["fallen leaning concrete electric utility pole road", "collapsed power pole tilted"],
    "exposed_wiring": ["dangling tangled exposed electrical wires pole", "burnt exposed electric socket wires wall"],
    "wires_touching_trees": ["power lines electrical wires touching tree branches", "overgrown tree branches power cables"],
    "damaged_transformer": ["damaged open electrical transformer box pole", "rusted sparking distribution transformer"],
    "burnt_meter_box": ["burnt melted electric meter junction box sparks", "charred electrical panel board"],
    "illegal_power_hook": ["illegal wire hook tapping electric pole India", "katiya power theft overhead wire"],
    "dangerous_building": ["cracked leaning dilapidated old building facade", "structural crack crumbling concrete wall"],
    "collapsed_wall": ["collapsed broken brick compound boundary wall", "fallen debris brick wall"],
    "damaged_school_building": ["dilapidated government school building cracked roof India", "damaged school classroom exterior"],
    "damaged_park_equipment": ["broken rusty park swing bench playground", "damaged outdoor park slide seesaw"],
    "vandalised_property": ["vandalized broken public bench statue bus shelter", "damaged public property graffiti"],
    "illegal_posters": ["walls covered political posters graffiti street India", "torn posters pasted public wall"],
    "damaged_crematorium": ["dilapidated broken crematorium shed wall India", "damaged cemetery boundary wall"],
    "footpath_encroachment": ["street hawkers stalls blocking footpath sidewalk India", "shops encroaching pedestrian pavement"],
    "illegal_hoarding": ["huge unauthorized billboard hoarding banner street India", "collapsed tilted street banner hoarding"],
    "illegal_construction": ["unauthorized brick construction encroachment footpath", "illegal building construction narrow lane"],
    "lake_encroachment": ["slum buildings encroaching lake edge waterbody", "construction debris filling pond lake"],
    "illegal_sand_mining": ["sand mining truck excavator riverbank pits India", "riverbank sand excavation"],
    "illegal_tree_cutting": ["fresh cut tree stump logs deforestation", "cut down tree trunk roadside"],
    "fallen_tree": ["uprooted fallen tree blocking street road", "large broken tree branch fallen road"],
    "dangerous_tree": ["dead dry leaning tree tilted near building road", "hollow rotting tree risk falling"],
    "crop_stubble_fire": ["agricultural field crop stubble burning fire smoke India", "farm straw burning thick smoke"],
    "industrial_pollution": ["factory chimney thick black smoke pollution", "dark industrial chemical effluent pipe water"],
    "construction_dust": ["dusty building construction site no green net", "concrete debris dust cloud construction"],
    "stray_cattle": ["cows stray cattle sitting middle road traffic India", "buffaloes walking Indian street"],
    "injured_animal": ["injured bleeding stray dog cow street rescue", "wounded street animal"],
    "stray_dog_pack": ["pack of stray street dogs together road India", "group of stray dogs school gate"],
    "damaged_village_road": ["muddy broken rural village dirt road India", "unpaved kuccha road potholes"],
    "broken_canal": ["broken concrete irrigation canal wall leak water", "damaged rural water canal embankment"],
    "damaged_panchayat_building": ["cracked old village gram panchayat office building India", "dilapidated rural government building"],
    "broken_solar_light": ["broken tilted solar street light panel pole", "damaged solar lamp post village"],
    "damaged_ration_shop": ["old dilapidated ration shop building India", "cracked concrete small shop shutter"],
    "no_ramp": ["public building entrance stairs no wheelchair ramp", "steep steps entrance without ramp"],
    "broken_tactile_paving": ["broken cracked yellow tactile paving blocks sidewalk", "damaged braille sidewalk tiles"],
    "blocked_wheelchair_path": ["wheelchair sidewalk blocked parked scooter pole", "obstructed accessible ramp footpath"],
    "broken_furniture": ["broken wooden classroom desk bench chair leg", "damaged hostel bed cupboard broken door"],
    "broken_window": ["shattered broken glass window pane frame", "torn window mosquito mesh net"],
    "damp_wall_mould": ["damp wall black mold peeling paint seepage", "water stain fungus interior wall"],
    "ceiling_leak": ["leaking wet ceiling water dripping damp roof", "water damaged peeling roof ceiling"],
    "broken_fan_light": ["broken bent ceiling fan hanging tubelight", "damaged electrical switchboard light fixture"],
    "overloaded_socket": ["overloaded power strip extension board too many plugs", "tangled electric plugs socket hazard"],
    "dirty_corridor": ["dirty littered building hallway corridor floor trash", "unclean stained hostel corridor"],
    "dirty_water_cooler": ["rusted dirty drinking water cooler steel dispenser", "moss algae stained water cooler"],
    "broken_geyser": ["damaged leaking electric wall water heater geyser", "rusted broken bathroom geyser"],
    "pest_infestation": ["cockroaches rats bedbugs termites indoor floor wall", "insect pest infestation kitchen room"],
    "broken_tap_flush": ["broken bathroom faucet tap leaking flush tank", "damaged shower head washroom pipe"],
    "broken_stall_door": ["broken public restroom toilet stall door latch lock", "missing door bathroom cubicle"],
    "no_soap": ["empty broken wall liquid soap dispenser washroom", "missing soap dispenser sink bathroom"],
    "contaminated_food": ["fly insect cockroach hair found in cooked food plate", "unhygienic contaminated meal"],
    "spoiled_food": ["moldy rotten stale food rice bread vegetables", "spoilt fungus food dish"],
    "uncovered_food": ["open uncovered cooked food trays canteen flies", "exposed mess food buffet without lid"],
    "unhygienic_kitchen": ["filthy greasy dirty restaurant kitchen floor walls", "messy unhygienic cooking area"],
    "dirty_utensils": ["stack of dirty unwashed oily metal plates utensils", "stained filthy canteen dishes"],
    "kitchen_garbage": ["overflowing trash dustbin next to cooking stove kitchen", "garbage waste pile inside kitchen"],
    "dirty_water_container": ["dirty stained plastic water drum bucket storage", "algae murky drinking water tank container"],
    "damaged_board": ["cracked scratched dirty classroom blackboard whiteboard", "peeling broken green chalkboard"],
    "projector_not_working": ["classroom ceiling projector blank screen error", "broken hanging multimedia projector"],
    "broken_classroom_door": ["broken wooden classroom door hinge lock", "damaged cracked door panel room"],
    "damaged_lab_equipment": ["broken laboratory glassware microscope equipment bench", "damaged science lab apparatus"],
    "unlabelled_chemicals": ["chemical reagent bottles missing labels open cap lab", "messy unlabelled lab bottles"],
    "missing_safety_gear": ["empty first aid kit box wall lab", "laboratory bench without safety goggles gloves"],
    "broken_fume_hood": ["broken cracked glass laboratory fume hood", "damaged chemistry exhaust hood"],
    "broken_computer": ["cracked broken desktop computer monitor keyboard lab", "damaged PC screen computer lab"],
    "damaged_books": ["torn ripped damaged water-soaked library books", "broken book binding messy shelf"],
    "broken_pathway": ["broken cracked concrete walkway stairs steps", "damaged outdoor paved pathway"],
    "broken_gate_wall": ["broken rusted metal iron gate collapsed wall", "damaged campus boundary wall"],
    "overgrown_vegetation": ["overgrown wild grass weeds bushes covering pathway", "untrimmed thick bushes campus"],
    "damaged_court": ["cracked peeling basketball badminton court asphalt", "torn damaged artificial turf field"],
    "broken_sports_equipment": ["torn broken football goal net basketball hoop", "damaged cricket net sports gear"],
    "damaged_gym_equipment": ["broken torn gym bench rusted dumbbell treadmill", "damaged fitness exercise machine"],
    "expired_extinguisher": ["red fire extinguisher pressure gauge expired tag", "empty dusty fire extinguisher cylinder"],
    "blocked_exit": ["emergency exit door blocked boxes chairs", "obstructed fire exit hallway"],
    "broken_railing": ["broken bent rusted staircase handrail railing", "missing metal stair railing"],
    "broken_cctv": ["broken hanging damaged CCTV security camera", "smashed dome security camera"],
    "damaged_parking": ["cracked pothole concrete parking lot area", "damaged roof parking shed"],
    "damaged_college_bus": ["torn broken bus seats cracked window glass interior", "damaged school college bus seat"],
    "blocked_bus_bay": ["cars blocking bus bay stop parking area", "congested unsafe bus parking zone"],
    "no_ramp_or_lift": ["building stairs without elevator or wheelchair ramp", "inaccessible entrance steps"],
    "broken_lift": ["out of order elevator lift broken door buttons", "damaged lift control panel"],
}


def build_prompts(model_class: str, descs: list[str], groups: list[str]) -> list[str]:
    """Generate diverse, natural SigLIP prompts for zero-shot & CLIP self-consistency filtering."""
    readable = model_class.replace("_", " ")
    primary_desc = descs[0].lower()
    prompts = [
        f"a photo of {readable}",
        f"a mobile phone photo showing {primary_desc}",
        f"an Indian civic or campus photo of {primary_desc}",
        f"real world photo documenting {readable}",
    ]
    if len(descs) > 1:
        prompts.append(f"a photo showing {descs[1].lower()}")
    if "District" in groups or any("road" in g.lower() or "water" in g.lower() for g in groups):
        prompts.append(f"street view evidence of {readable} in India")
    return list(dict.fromkeys(prompts))


def main() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    labels_out = []
    by_model_class: dict[str, list[dict]] = defaultdict(list)

    for row in RAW_ROWS:
        label, domain, group, desc, status, dataset, link, keywords, photo_ok, note, model_class = row
        entry = {
            "label": label,
            "domain": domain.lower(),
            "group": group,
            "description": desc,
            "data_status": status,
            "dataset": dataset,
            "link": link,
            "keywords": keywords,
            "photo_ok": photo_ok,
            "is_mushkil": photo_ok == "Mushkil",
            "note": note,
            "model_class": model_class,
        }
        labels_out.append(entry)
        by_model_class[model_class].append(entry)

    # Aggregate unique model classes
    classes_out = {}
    groups_by_domain: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    prompts_out = {}
    tier_counts = {"Ready": 0, "Partial": 0, "Auto-download": 0}

    for mc, entries in sorted(by_model_class.items()):
        domains = sorted({e["domain"] for e in entries})
        groups = sorted({e["group"] for e in entries})
        descs = list(dict.fromkeys(e["description"] for e in entries))
        statuses = {e["data_status"] for e in entries}
        if "Ready" in statuses:
            best_tier = "Ready"
        elif "Partial" in statuses:
            best_tier = "Partial"
        else:
            best_tier = "Auto-download"
        tier_counts[best_tier] += 1

        # Target clean images per unique class (keeps total dataset compact for 21 GB free disk)
        target_clean = 60 if best_tier == "Ready" else (48 if best_tier == "Partial" else 40)

        queries = list(dict.fromkeys([e["keywords"] for e in entries] + EXTRA_QUERIES.get(mc, [])))
        aug_profile = {
            "horizontal_flip": True,
            "vertical_flip": False,
            "color_jitter": mc not in COLOR_SENSITIVE,
            "brightness_shift": mc not in DAYLIGHT_SENSITIVE,
            "mild_rotation": True,
            "mild_crop": True,
            "jpeg_noise": True,
        }

        classes_out[mc] = {
            "model_class": mc,
            "labels": [e["label"] for e in entries],
            "domains": domains,
            "groups": groups,
            "descriptions": descs,
            "tier": best_tier,
            "is_mushkil": any(e["is_mushkil"] for e in entries),
            "target_clean_images": target_clean,
            "search_queries": queries,
            "aug_profile": aug_profile,
            "dataset_sources": sorted({e["dataset"] for e in entries if e["dataset"]}),
        }
        prompts_out[mc] = build_prompts(mc, descs, groups)

        for e in entries:
            if mc not in groups_by_domain[e["domain"]][e["group"]]:
                groups_by_domain[e["domain"]][e["group"]].append(mc)

    # Group-level prompts for Stage 1 hierarchical soft routing
    group_prompts = {}
    for domain, gmap in groups_by_domain.items():
        for gname in sorted(gmap):
            key = f"{domain}::{gname}"
            gclean = gname.lower()
            group_prompts[key] = [
                f"a photo of a {gclean} issue in a {domain}",
                f"public grievance photo related to {gclean}",
                f"evidence of a problem involving {gclean}",
            ]

    manifest = {
        "summary": {
            "total_domain_labels": len(labels_out),
            "district_labels": sum(1 for e in labels_out if e["domain"] == "district"),
            "college_labels": sum(1 for e in labels_out if e["domain"] == "college"),
            "unique_model_classes": len(classes_out),
            "mushkil_domain_labels": sum(1 for e in labels_out if e["is_mushkil"]),
            "tier_counts_unique_classes": tier_counts,
        },
        "labels": labels_out,
        "model_classes": classes_out,
        "domain_groups": {d: dict(sorted(g.items())) for d, g in sorted(groups_by_domain.items())},
    }

    with open(CONFIG_DIR / "labels_master.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)

    with open(CONFIG_DIR / "prompts.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "backbone": "google/siglip-base-patch16-224",
                "negative_prompts": [
                    "a cartoon drawing or illustration or icon",
                    "a text poster infographic meme or screenshot",
                    "a portrait selfie headshot of a person",
                    "a blank white image or logo watermark",
                ],
                "class_prompts": prompts_out,
                "group_prompts": group_prompts,
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    print("=== MANIFEST BUILT SUCCESSFULLY ===")
    for k, v in manifest["summary"].items():
        print(f"  {k}: {v}")
    print(f"  district unique model_classes: {len({e['model_class'] for e in labels_out if e['domain']=='district'})}")
    print(f"  college unique model_classes: {len({e['model_class'] for e in labels_out if e['domain']=='college'})}")
    print(f"  group prompts count: {len(group_prompts)}")


if __name__ == "__main__":
    main()
