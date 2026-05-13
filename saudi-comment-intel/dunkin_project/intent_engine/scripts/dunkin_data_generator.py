"""
Dunkin' Saudi Arabia — TikTok-style Synthetic Comment Generator
================================================================
Generates raw-format synthetic Arabic TikTok comments matching the
column schema of real scraped data:

    Unique ID | Name | Date | Likes | Comment | Profile ID | Author URL | Comment URL

The output has NO sentiment / dialect / topic labels — exactly like
real scraped data. In production you scrape first, then hand to
annotators (or a labeling model) downstream.

For synthetic supervised experiments only, the truth labels used during
generation can be retrieved separately via `generate(with_truth=True)`,
which returns (raw_df, truth_df) — the raw_df is what you would have
seen "in the wild", the truth_df is the oracle for evaluation.

Usage:
    from dunkin_data_generator import DunkinSyntheticDataGenerator
    gen = DunkinSyntheticDataGenerator(seed=42)
    df = gen.generate(n_samples=500)                  # raw, no labels
    raw, truth = gen.generate(500, with_truth=True)   # also get oracle
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


# =============================================================================
# COMMENT TEMPLATES
# =============================================================================
# Templates carry internal sentiment/dialect/topic metadata for balanced
# sampling. These labels NEVER appear in the public DataFrame output —
# they only live inside the generator for sampling control.

TEMPLATES: List[Dict[str, str]] = [
    # =======================  SHORT REACTIONS  ============================
    # Real TikTok comments are often very short — single questions, emoji
    # reactions, brief opinions. Mirror that pattern.
    {"text": "في كل الفروع ؟", "sentiment": "neutral", "dialect": "general", "topic": "inquiry"},
    {"text": "متى يجيكم؟", "sentiment": "neutral", "dialect": "general", "topic": "inquiry"},
    {"text": "وش اسمه بالظبط", "sentiment": "neutral", "dialect": "general", "topic": "inquiry"},
    {"text": "كم سعره", "sentiment": "neutral", "dialect": "general", "topic": "pricing"},
    {"text": "متوفر دليفري ؟", "sentiment": "neutral", "dialect": "general", "topic": "delivery_speed"},
    {"text": "والله شكله لذيذ", "sentiment": "positive", "dialect": "general", "topic": "donut_freshness"},
    {"text": "تجربتي معه كانت رهيبه", "sentiment": "positive", "dialect": "general", "topic": "general"},
    {"text": "احس بايخ", "sentiment": "negative", "dialect": "general", "topic": "general"},
    {"text": "ما عجبني", "sentiment": "negative", "dialect": "general", "topic": "general"},
    {"text": "جربته صدق طعمه يخبل", "sentiment": "positive", "dialect": "hijazi", "topic": "donut_freshness"},
    {"text": "نبيه يرجع 😭", "sentiment": "positive", "dialect": "general", "topic": "seasonal_drinks"},
    {"text": "اللهم زدنا ولا تنقصنا", "sentiment": "positive", "dialect": "general", "topic": "general"},
    {"text": "هذا اللي ناقصنا", "sentiment": "negative", "dialect": "general", "topic": "general"},
    {"text": "ابي اجربه ضروري", "sentiment": "neutral", "dialect": "general", "topic": "inquiry"},
    {"text": "والله انه يستاهل", "sentiment": "positive", "dialect": "general", "topic": "general"},
    {"text": "كنت اتمنى اجربه بس مالقيته", "sentiment": "negative", "dialect": "general", "topic": "seasonal_drinks"},
    {"text": "بصراحه افضل من ستاربكس", "sentiment": "positive", "dialect": "general", "topic": "coffee_quality"},
    {"text": "ليش غالي كذا", "sentiment": "negative", "dialect": "general", "topic": "pricing"},
    {"text": "تستاهلون كل خير", "sentiment": "positive", "dialect": "general", "topic": "staff_behavior"},
    {"text": "ابد ما لقيته في فرعي", "sentiment": "negative", "dialect": "general", "topic": "seasonal_drinks"},
    {"text": "[Sticker] لذيذ مرة", "sentiment": "positive", "dialect": "general", "topic": "donut_freshness"},
    {"text": "[Sticker]", "sentiment": "neutral", "dialect": "general", "topic": "general"},
    {"text": "واو", "sentiment": "positive", "dialect": "general", "topic": "general"},
    {"text": "يخبل والله", "sentiment": "positive", "dialect": "general", "topic": "general"},
    {"text": "نفسي اجربه", "sentiment": "neutral", "dialect": "general", "topic": "inquiry"},
    {"text": "عرفونا متى يجي", "sentiment": "neutral", "dialect": "general", "topic": "seasonal_drinks"},
    {"text": "والله انكم تجنون", "sentiment": "positive", "dialect": "general", "topic": "general"},
    {"text": "تطبيقكم كارثه", "sentiment": "negative", "dialect": "general", "topic": "app_errors"},
    {"text": "ما يفتح التطبيق", "sentiment": "negative", "dialect": "general", "topic": "app_errors"},
    {"text": "طيب وش بقى يا دانكن", "sentiment": "negative", "dialect": "general", "topic": "general"},

    # =======================  NAJDI — POSITIVE  ===========================
    {"text": "والله قهوة دانكن أحسن من ستاربكس، خاصة الآيس أمريكانو", "sentiment": "positive", "dialect": "najdi", "topic": "coffee_quality"},
    {"text": "الدونات اليوم كانت طازة ولذيذة جداً، شكراً دانكن", "sentiment": "positive", "dialect": "najdi", "topic": "donut_freshness"},
    {"text": "موظف فرع العليا كان مره ذوق، يستاهل ترقية والله", "sentiment": "positive", "dialect": "najdi", "topic": "staff_behavior"},
    {"text": "افضل قهوة في الرياض، ما اقدر ابدا يومي بدونها", "sentiment": "positive", "dialect": "najdi", "topic": "coffee_quality"},
    {"text": "جربت السيزونال درنك الجديد ومرة عجبني، تستاهلون", "sentiment": "positive", "dialect": "najdi", "topic": "seasonal_drinks"},
    {"text": "كل مره اطلب من التطبيق ييجي بسرعة وطازج، استمروا", "sentiment": "positive", "dialect": "najdi", "topic": "delivery_speed"},
    {"text": "الدونات بطعم الشوكولاته خرافيه، جربوها", "sentiment": "positive", "dialect": "najdi", "topic": "donut_freshness"},
    {"text": "دانكن دونتس احسن خيار للفطور قبل الدوام، سريع ولذيذ", "sentiment": "positive", "dialect": "najdi", "topic": "general"},
    {"text": "الكولد برو حقكم مرة لذيذ، صراحه يستاهل الفلوس", "sentiment": "positive", "dialect": "najdi", "topic": "coffee_quality"},
    {"text": "البمبكن سبايس لاتيه رجع وانا فرحان كنه عيد", "sentiment": "positive", "dialect": "najdi", "topic": "seasonal_drinks"},

    # =======================  NAJDI — NEGATIVE  ===========================
    {"text": "ليش الأسعار غاليه كذا؟ دونات بـ ١٥ ريال شي غير منطقي", "sentiment": "negative", "dialect": "najdi", "topic": "pricing"},
    {"text": "فرع الرياض جاليري الخدمة بطيئه جداً، انتظرت ٣٠ دقيقة", "sentiment": "negative", "dialect": "najdi", "topic": "delivery_speed"},
    {"text": "الموظف ما كان متعاون ابداً، ردوده حاده وما يبتسم", "sentiment": "negative", "dialect": "najdi", "topic": "staff_behavior"},
    {"text": "التطبيق ما يشتغل عندي من اسبوع، حاولت احدثه ونفس المشكله", "sentiment": "negative", "dialect": "najdi", "topic": "app_errors"},
    {"text": "طلبت اونلاين وجاني الطلب بارد وغلط، حسبي الله", "sentiment": "negative", "dialect": "najdi", "topic": "delivery_speed"},
    {"text": "الدونات كانت قديمه ويابسه، اكيد من امس الاول", "sentiment": "negative", "dialect": "najdi", "topic": "donut_freshness"},
    {"text": "ليش دايم خالصين الفرابتشينو الموسمي؟ كل ما اجي ما الاقي", "sentiment": "negative", "dialect": "najdi", "topic": "seasonal_drinks"},
    {"text": "التوصيل ياخذ ساعه احياناً، القهوة توصلني بارده", "sentiment": "negative", "dialect": "najdi", "topic": "delivery_speed"},
    {"text": "الاسعار طلعت مره، ما عاد فيه قيمه للفلوس", "sentiment": "negative", "dialect": "najdi", "topic": "pricing"},
    {"text": "خدمة الكاشير في فرع الملز سيئه جداً، يستاهل تدريب جديد", "sentiment": "negative", "dialect": "najdi", "topic": "staff_behavior"},
    {"text": "التطبيق طلع لي ايرور ثلاث مرات وانا احاول ادفع", "sentiment": "negative", "dialect": "najdi", "topic": "app_errors"},

    # =======================  NAJDI — NEUTRAL  ============================
    {"text": "السلام عليكم، هل عندكم خيارات صحيه او دونات بدون سكر؟", "sentiment": "neutral", "dialect": "najdi", "topic": "inquiry"},
    {"text": "متى ترجع قهوة البمبكن سبايس؟ كنت احبها وايد", "sentiment": "neutral", "dialect": "najdi", "topic": "seasonal_drinks"},
    {"text": "هل التطبيق يدعم الدفع بمدى؟ او بس فيزا وماستر؟", "sentiment": "neutral", "dialect": "najdi", "topic": "app_errors"},
    {"text": "في فروع جديده قريب في شمال الرياض؟", "sentiment": "neutral", "dialect": "najdi", "topic": "inquiry"},
    {"text": "هل التوصيل متوفر ٢٤ ساعه؟", "sentiment": "neutral", "dialect": "najdi", "topic": "delivery_speed"},

    # =======================  HIJAZI — POSITIVE  ==========================
    {"text": "والله القهوة عندكم مرة لذيذه، احسن من اي مكان في جده", "sentiment": "positive", "dialect": "hijazi", "topic": "coffee_quality"},
    {"text": "الدونات بنكهة الفراوله جنان والله، احب طعمها", "sentiment": "positive", "dialect": "hijazi", "topic": "donut_freshness"},
    {"text": "موظفين فرع التحليه مرة ذوق ومحترمين، يعطيكم العافيه", "sentiment": "positive", "dialect": "hijazi", "topic": "staff_behavior"},
    {"text": "السيزونال درنك الجديد طلع مرة لذيذ، احسن من ستاربكس", "sentiment": "positive", "dialect": "hijazi", "topic": "seasonal_drinks"},
    {"text": "تجربتي في فرع الكورنيش كانت مرة حلوه، المكان نضيف", "sentiment": "positive", "dialect": "hijazi", "topic": "general"},
    {"text": "احب الدونات بنكهة البوسطن كريم، مرة لذيذه وطازجه دايم", "sentiment": "positive", "dialect": "hijazi", "topic": "donut_freshness"},
    {"text": "الافالنش حقكم احسن مشروب في الصيف، يجنن", "sentiment": "positive", "dialect": "hijazi", "topic": "coffee_quality"},
    {"text": "شكراً دانكن جده على الخدمه السريعه والذوق العالي", "sentiment": "positive", "dialect": "hijazi", "topic": "staff_behavior"},
    {"text": "المشروب الموسمي بنكهة البندق فجر، اقترح يبقى دايم", "sentiment": "positive", "dialect": "hijazi", "topic": "seasonal_drinks"},
    {"text": "الدليفري في الحمرا كان مرة سريع، ما توقعت يجي بهالسرعه", "sentiment": "positive", "dialect": "hijazi", "topic": "delivery_speed"},

    # =======================  HIJAZI — NEGATIVE  ==========================
    {"text": "يا جماعة الدونات اليوم كانت بايته، احس انها من امس", "sentiment": "negative", "dialect": "hijazi", "topic": "donut_freshness"},
    {"text": "الاسعار في جده طلعت مرة، ما عاد نقدر نشرب قهوة كل يوم", "sentiment": "negative", "dialect": "hijazi", "topic": "pricing"},
    {"text": "فرع الروضه الخدمه فيه سيئه مرة، تاخير شديد", "sentiment": "negative", "dialect": "hijazi", "topic": "staff_behavior"},
    {"text": "ليش دايم ينتهي عندكم الكرامل ماكياتو؟", "sentiment": "negative", "dialect": "hijazi", "topic": "seasonal_drinks"},
    {"text": "التطبيق حقكم مرة سيء، يعلق ويطلعني فجاءه كل مره", "sentiment": "negative", "dialect": "hijazi", "topic": "app_errors"},
    {"text": "طلبت من جاهز ووصلني بعد ساعتين، القهوه طبعا بارده", "sentiment": "negative", "dialect": "hijazi", "topic": "delivery_speed"},
    {"text": "الموظف كان مرة خبيث، رد علي بطريقه ما تليق", "sentiment": "negative", "dialect": "hijazi", "topic": "staff_behavior"},
    {"text": "الدونات حقتكم تغيرت، الطعم مو نفس الاول", "sentiment": "negative", "dialect": "hijazi", "topic": "donut_freshness"},
    {"text": "حطيت طلب من ساعتين ولسا ما وصل", "sentiment": "negative", "dialect": "hijazi", "topic": "delivery_speed"},
    {"text": "غاليه القهوه عندكم مقارنه بالكميه، نص الكاسه ثلج", "sentiment": "negative", "dialect": "hijazi", "topic": "pricing"},
    {"text": "موظفة الكاشير ما ترد سلام، كأنها مجبوره على الشغل", "sentiment": "negative", "dialect": "hijazi", "topic": "staff_behavior"},

    # =======================  HIJAZI — NEUTRAL  ===========================
    {"text": "السلام عليكم، عندكم برنامج نقاط او خصومات للطلاب؟", "sentiment": "neutral", "dialect": "hijazi", "topic": "inquiry"},
    {"text": "هل ممكن اطلب دونات بدون سكر للسكري؟", "sentiment": "neutral", "dialect": "hijazi", "topic": "inquiry"},
    {"text": "متى يفتح فرع الكورنيش بالظبط؟", "sentiment": "neutral", "dialect": "hijazi", "topic": "inquiry"},
    {"text": "هل تقبلون طلبيات للمناسبات الكبيره؟", "sentiment": "neutral", "dialect": "hijazi", "topic": "inquiry"},

    # =======================  EASTERN — POSITIVE  =========================
    {"text": "والله قهوة دانكن في الخبر كلش زينه، احسن من غيرها", "sentiment": "positive", "dialect": "eastern", "topic": "coffee_quality"},
    {"text": "الدونات حقكم في الدمام يجنن، خاصه الجلازد", "sentiment": "positive", "dialect": "eastern", "topic": "donut_freshness"},
    {"text": "موظفين فرع الراكه كلش طيبين، يستاهلون كل خير", "sentiment": "positive", "dialect": "eastern", "topic": "staff_behavior"},
    {"text": "احب اجي دانكن قبل الدوام، الكولد برو يفتح النفس صباحاً", "sentiment": "positive", "dialect": "eastern", "topic": "coffee_quality"},
    {"text": "السيزونال درنك الجديد لذيذ مرة، شكراً للابداع", "sentiment": "positive", "dialect": "eastern", "topic": "seasonal_drinks"},
    {"text": "الفرع في الكورنيش كلش حلو، اطل على البحر مع قهوتي", "sentiment": "positive", "dialect": "eastern", "topic": "general"},
    {"text": "الموظفة كانت كلش لطيفه، شرحت لي المنيو بكل صبر", "sentiment": "positive", "dialect": "eastern", "topic": "staff_behavior"},
    {"text": "الدونات الجديده بنكهة المانجو كلش لذيذه، تستاهل التجربه", "sentiment": "positive", "dialect": "eastern", "topic": "donut_freshness"},
    {"text": "افضل قهوة في الشرقيه بدون منازع، احييكم", "sentiment": "positive", "dialect": "eastern", "topic": "coffee_quality"},
    {"text": "الدليفري وصل قبل الوقت المتوقع، شغل احترافي", "sentiment": "positive", "dialect": "eastern", "topic": "delivery_speed"},

    # =======================  EASTERN — NEGATIVE  =========================
    {"text": "في الخبر الفرع يخلص الدونات بسرعه، خاصه المشكله", "sentiment": "negative", "dialect": "eastern", "topic": "donut_freshness"},
    {"text": "اسعاركم غاليه كلش، شي ما يتحمل صراحه", "sentiment": "negative", "dialect": "eastern", "topic": "pricing"},
    {"text": "خدمه فرع الدمام سيئه، الموظف ما يعرف يخدم زبون", "sentiment": "negative", "dialect": "eastern", "topic": "staff_behavior"},
    {"text": "التطبيق يهنق كل شوي، ما اقدر اكمل طلبي", "sentiment": "negative", "dialect": "eastern", "topic": "app_errors"},
    {"text": "الدونات اليوم كانت يابسه وبايته، حسبي الله", "sentiment": "negative", "dialect": "eastern", "topic": "donut_freshness"},
    {"text": "وين السيزونال درنك يا دانكن؟ كل ما اسأل يقولون نفذ", "sentiment": "negative", "dialect": "eastern", "topic": "seasonal_drinks"},
    {"text": "التوصيل بطيء كلش في الخبر، ساعه ونص لطلب صغير", "sentiment": "negative", "dialect": "eastern", "topic": "delivery_speed"},
    {"text": "الكاشير ما رد سلام، اسلوب غير محترم بالمره", "sentiment": "negative", "dialect": "eastern", "topic": "staff_behavior"},
    {"text": "غيرتو طعم القهوه؟ صارت تحت المستوى مرة", "sentiment": "negative", "dialect": "eastern", "topic": "coffee_quality"},
    {"text": "الاسعار كل شهر تطلع، ابطلت اشرب من عندكم", "sentiment": "negative", "dialect": "eastern", "topic": "pricing"},

    # =======================  EASTERN — NEUTRAL  ==========================
    {"text": "هل عندكم فروع في القطيف؟", "sentiment": "neutral", "dialect": "eastern", "topic": "inquiry"},
    {"text": "متى يرجع نكهة البندق؟ كانت كلش زينه", "sentiment": "neutral", "dialect": "eastern", "topic": "seasonal_drinks"},
    {"text": "هل التطبيق يقبل آبل باي في الشرقيه؟", "sentiment": "neutral", "dialect": "eastern", "topic": "app_errors"},
    {"text": "حد جرب الدونات الجديده؟ تستاهل ولا لا؟", "sentiment": "neutral", "dialect": "eastern", "topic": "inquiry"},

    # =======================  SOUTHERN — POSITIVE  ========================
    {"text": "والله دانكن في ابها كنز، القهوه لذيذه ومنعشه", "sentiment": "positive", "dialect": "southern", "topic": "coffee_quality"},
    {"text": "الدونات حقتكم في خميس مشيط مره طيبه", "sentiment": "positive", "dialect": "southern", "topic": "donut_freshness"},
    {"text": "الموظفين هنا في الجنوب ذوق وكلهم ابتسامه", "sentiment": "positive", "dialect": "southern", "topic": "staff_behavior"},
    {"text": "قهوتكم تنعش الجو البارد عندنا، شكراً دانكن", "sentiment": "positive", "dialect": "southern", "topic": "coffee_quality"},
    {"text": "تجربتي في فرع الموسى مول كانت ممتازه", "sentiment": "positive", "dialect": "southern", "topic": "general"},
    {"text": "افضل فطور قبل الجامعه هو دانكن، ما اقدر بدونه", "sentiment": "positive", "dialect": "southern", "topic": "general"},
    {"text": "السيزونال درنك تحفه، اخيراً وصل للجنوب", "sentiment": "positive", "dialect": "southern", "topic": "seasonal_drinks"},
    {"text": "احييكم على الجوده، الدونات طازه دايم في ابها", "sentiment": "positive", "dialect": "southern", "topic": "donut_freshness"},
    {"text": "افتتحوا فرع جديد في النماص واخيراً، شكراً", "sentiment": "positive", "dialect": "southern", "topic": "general"},

    # =======================  SOUTHERN — NEGATIVE  ========================
    {"text": "حنا هنا في ابها ما نلقى الفرابتشينو الموسمي، ليش يا دانكن؟", "sentiment": "negative", "dialect": "southern", "topic": "seasonal_drinks"},
    {"text": "الفروع في الجنوب قليله، نتمنى تزيدون", "sentiment": "negative", "dialect": "southern", "topic": "general"},
    {"text": "الاسعار في نجران غاليه، ما يتحمل الراتب", "sentiment": "negative", "dialect": "southern", "topic": "pricing"},
    {"text": "الموظف في فرع جازان ما رد علي بذوق", "sentiment": "negative", "dialect": "southern", "topic": "staff_behavior"},
    {"text": "الدونات تجي للجنوب متاخره، احس انها مو طازه", "sentiment": "negative", "dialect": "southern", "topic": "donut_freshness"},
    {"text": "التطبيق ما يدعم فرعنا في خميس مشيط، ليش؟", "sentiment": "negative", "dialect": "southern", "topic": "app_errors"},
    {"text": "التوصيل في ابها بطيء كثير، طلبتي بردت", "sentiment": "negative", "dialect": "southern", "topic": "delivery_speed"},
    {"text": "خلصت الدونات الساعه ١٠ صباحاً، كيف؟", "sentiment": "negative", "dialect": "southern", "topic": "donut_freshness"},
    {"text": "غاليه القهوه مقارنه بفروع الرياض، ما ادري ليش الفرق", "sentiment": "negative", "dialect": "southern", "topic": "pricing"},
    {"text": "النكهات الموسميه ما تجي للجنوب، نحس انفسنا منسيين", "sentiment": "negative", "dialect": "southern", "topic": "seasonal_drinks"},

    # =======================  SOUTHERN — NEUTRAL  =========================
    {"text": "متى يفتح فرع جديد في النماص؟", "sentiment": "neutral", "dialect": "southern", "topic": "inquiry"},
    {"text": "هل عندكم منيو نباتي؟", "sentiment": "neutral", "dialect": "southern", "topic": "inquiry"},
    {"text": "هل التطبيق يشتغل في ابها زين؟", "sentiment": "neutral", "dialect": "southern", "topic": "app_errors"},
    {"text": "هل الفروع في الجنوب تفتح ٢٤ ساعه؟", "sentiment": "neutral", "dialect": "southern", "topic": "inquiry"},
]


# =============================================================================
# AUXILIARY DATA
# =============================================================================

EMOJIS_BY_SENTIMENT: Dict[str, List[str]] = {
    "positive": ["😍", "🥰", "❤️", "🔥", "👏", "👍", "🌹", "✨", "⭐", "🙏",
                 "😋", "☕", "🍩", "💯", "🤩", "🩷", "🧡", "♥️", "🥹", "🫶"],
    "negative": ["😡", "😤", "😠", "👎", "😩", "🙄", "🤬", "🤢", "🥶", "💸",
                 "😒", "😞", "😣", "😫", "💔", "🤦‍♀️", "🤦", "😭"],
    "neutral":  ["🤔", "👀", "🙏", "💭", "❓", "🧐", "📍", "👇", "✨"],
}

# Realistic TikTok-style username building blocks
USERNAME_STEMS: List[str] = [
    "sara", "nora", "reem", "lama", "hala", "rana", "maha", "shahad", "amal",
    "asma", "rahaf", "noura", "leen", "joud", "abeer", "ghada", "rawan", "dana",
    "mona", "fatma", "hanan", "abdullah", "ahmed", "khalid", "faisal", "saud",
    "mohammed", "fahad", "yousef", "salman", "naif", "majed", "omar", "turki",
    "abdulrahman", "bandar", "talal", "waleed", "sultan", "hisham", "rakan",
    "manal", "mimi", "luluh", "lulu", "saro", "miimn", "raan", "noof",
    "stark", "rekone", "aolo", "ola",
]
USERNAME_INFIXES: List[str] = ["", "_", ".", "_.", "._", "..", "__"]

# Display names — Arabic with realistic styling
ARABIC_FIRST_NAMES: List[str] = [
    "سارة", "نورة", "ريم", "لمى", "هالة", "رنا", "مها", "شهد", "أمل",
    "أسماء", "رهف", "نور", "لين", "جود", "عبير", "غادة", "روان", "دانا",
    "منى", "فاطمة", "حنان", "ميمي", "لولو", "نوف", "مياو",
    "عبدالله", "أحمد", "خالد", "فيصل", "سعود", "محمد", "فهد",
    "يوسف", "سلمان", "نايف", "ماجد", "عمر", "تركي", "عبدالرحمن",
    "بندر", "طلال", "وليد", "سلطان", "هشام", "راكان",
]
ARABIC_STYLED_NAMES: List[str] = [
    "رَوآن.", "مياو", "ريري", "نَوارة", "هَتون", "جَنى", "روفي", "ميرا",
    "لِين.", "نَدى", "شُموخ", "هَيا", "روزا", "تُوتا", "مَيُّر",
]
ENGLISH_NAMES: List[str] = [
    "Nada Alharbi", "Reem A.", "Sara K.", "Mohammed S.", "Khalid H.",
    "Lama Otb.", "Fahad", "Yousef A.", "Asma", "Hala T.", "stark4eveer",
    "Faisal M.", "Joud", "Abdullah", "noof", "rana.",
]
NAME_EMOJIS: List[str] = ["🦋", "🌸", "✨", "🩷", "🌹", "☕", "🍩", "🌷", "🤍"]

# Common Arabic typo substitutions
TYPO_SUBS: Dict[str, List[str]] = {
    "ة": ["ه"], "ه": ["ة"], "أ": ["ا"], "إ": ["ا"], "آ": ["ا"],
    "ى": ["ي"], "ي": ["ى"], "ؤ": ["و"], "ئ": ["ي"],
}


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class GeneratorConfig:
    """Configurable generator parameters."""
    sentiment_dist: Dict[str, float] = None
    dialect_dist:   Optional[Dict[str, float]] = None
    date_start:     datetime = None
    date_end:       datetime = None
    typo_probability:        float = 0.15
    emoji_probability:       float = 0.70
    repeat_char_probability: float = 0.10
    viral_probability:       float = 0.05   # ~5% of comments are viral

    def __post_init__(self):
        if self.sentiment_dist is None:
            self.sentiment_dist = {"positive": 0.40, "negative": 0.40, "neutral": 0.20}
        if self.date_start is None:
            self.date_start = datetime(2025, 8, 1)
        if self.date_end is None:
            self.date_end = datetime(2026, 4, 30, 23, 59)


# =============================================================================
# GENERATOR
# =============================================================================

class DunkinSyntheticDataGenerator:
    """
    Reproducible synthetic-data generator producing TikTok-style raw
    comments for Dunkin' KSA. Output schema matches real scraped data:

        Unique ID | Name | Date | Likes | Comment | Profile ID
                  | Author URL | Comment URL

    NO sentiment / dialect / topic columns appear in the output.
    Use `generate(with_truth=True)` to also receive the oracle labels
    (useful for synthetic supervised experiments only).
    """

    OUTPUT_COLUMNS = [
        "Unique ID", "Name", "Date", "Likes",
        "Comment", "Profile ID", "Author URL", "Comment URL",
    ]

    def __init__(self, seed: int = 42, config: Optional[GeneratorConfig] = None):
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.config = config or GeneratorConfig()

        # Index templates by (sentiment, dialect) for fast sampling
        self._index: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
        for tpl in TEMPLATES:
            key = (tpl["sentiment"], tpl["dialect"])
            self._index.setdefault(key, []).append(tpl)

        # Templates tagged 'general' are short reactions usable for any dialect
        self._general_by_sentiment: Dict[str, List[Dict[str, str]]] = {}
        for tpl in TEMPLATES:
            if tpl["dialect"] == "general":
                self._general_by_sentiment.setdefault(tpl["sentiment"], []).append(tpl)

        self._dialects = [d for d in sorted({t["dialect"] for t in TEMPLATES})
                          if d != "general"]
        self._sentiments = sorted({t["sentiment"] for t in TEMPLATES})

        # Each generator instance has a small pool of video IDs — real
        # scraped data is usually drawn from a handful of videos.
        self._video_ids = [self._fake_snowflake_id() for _ in range(5)]

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def generate(
        self,
        n_samples: int = 500,
        with_truth: bool = False,
        add_noise: bool = True,
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Generate `n_samples` synthetic raw-format comments.

        Args:
            n_samples : number of records to generate
            with_truth: if True, also return a separate DataFrame with the
                        internal sentiment/dialect/topic labels. By default
                        only the raw scraped-format DataFrame is returned.
            add_noise : if True, augment text with emojis / typos / emphasis.

        Returns:
            raw_df  (default) — DataFrame with OUTPUT_COLUMNS only.
            (raw_df, truth_df) if with_truth=True. truth_df is indexed by
                row position in raw_df.
        """
        raw_rows = []
        truth_rows = []

        for i in range(n_samples):
            sentiment = self._sample_sentiment()
            template = self._pick_template(sentiment)

            text = template["text"]
            if add_noise:
                text = self._augment_text(text, sentiment)

            unique_id  = self._generate_unique_id()
            profile_id = self._fake_snowflake_id()
            video_id   = self.rng.choice(self._video_ids)
            comment_id = self._fake_snowflake_id()

            raw_rows.append({
                "Unique ID":   unique_id,
                "Name":        self._generate_display_name(),
                "Date":        self._generate_datetime(),
                "Likes":       self._generate_likes(sentiment),
                "Comment":     text,
                "Profile ID":  profile_id,
                "Author URL":  f"https://www.tiktok.com/share/user/{profile_id}",
                "Comment URL": f"https://www.tiktok.com/@{unique_id}/video/{video_id}?comment_id={comment_id}",
            })
            truth_rows.append({
                "_idx":     i,
                "sentiment": template["sentiment"],
                "dialect":  template["dialect"],
                "topic":    template["topic"],
            })

        raw_df = pd.DataFrame(raw_rows, columns=self.OUTPUT_COLUMNS)

        if with_truth:
            truth_df = pd.DataFrame(truth_rows).set_index("_idx")
            return raw_df, truth_df
        return raw_df

    def save_csv(self, df: pd.DataFrame, path: str) -> None:
        """Save with UTF-8 BOM so Excel renders Arabic correctly."""
        df.to_csv(path, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # text augmentation
    # ------------------------------------------------------------------
    def _augment_text(self, text: str, sentiment: str) -> str:
        if "[Sticker]" in text:
            return text  # leave stickers untouched
        if self.rng.random() < self.config.typo_probability:
            text = self._inject_typo(text)
        if self.rng.random() < self.config.repeat_char_probability:
            text = self._repeat_char(text)
        if self.rng.random() < self.config.emoji_probability:
            text = self._append_emojis(text, sentiment)
        return text

    def _inject_typo(self, text: str) -> str:
        candidates = [i for i, ch in enumerate(text) if ch in TYPO_SUBS]
        if not candidates:
            return text
        idx = self.rng.choice(candidates)
        sub = self.rng.choice(TYPO_SUBS[text[idx]])
        return text[:idx] + sub + text[idx + 1:]

    def _repeat_char(self, text: str) -> str:
        targets = [i for i, ch in enumerate(text) if ch in "ييواا"]
        if not targets:
            return text
        idx = self.rng.choice(targets)
        repeats = self.rng.randint(1, 3)
        return text[:idx] + text[idx] * repeats + text[idx:]

    def _append_emojis(self, text: str, sentiment: str) -> str:
        pool = EMOJIS_BY_SENTIMENT.get(sentiment, EMOJIS_BY_SENTIMENT["neutral"])
        n = self.rng.choices([1, 2, 3, 4, 5], weights=[40, 30, 15, 10, 5], k=1)[0]
        emojis = "".join(self.rng.choice(pool) for _ in range(n))
        sep = " " if text and not text.endswith(" ") else ""
        return f"{text}{sep}{emojis}"

    # ------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------
    def _sample_sentiment(self) -> str:
        sents, weights = zip(*self.config.sentiment_dist.items())
        return self.rng.choices(sents, weights=weights, k=1)[0]

    def _pick_template(self, sentiment: str) -> Dict[str, str]:
        """Mix short general-dialect reactions with longer dialect-specific ones."""
        # 30% chance of a general-dialect short reaction
        if self.rng.random() < 0.30:
            bucket = self._general_by_sentiment.get(sentiment, [])
            if bucket:
                return self.rng.choice(bucket)
        # otherwise: dialect-specific
        if self.config.dialect_dist:
            dials, weights = zip(*self.config.dialect_dist.items())
            dialect = self.rng.choices(dials, weights=weights, k=1)[0]
        else:
            dialect = self.rng.choice(self._dialects)
        bucket = self._index.get((sentiment, dialect), [])
        if not bucket:
            bucket = [t for t in TEMPLATES if t["sentiment"] == sentiment]
        return self.rng.choice(bucket)

    # ------------------------------------------------------------------
    # username / name / IDs / URLs
    # ------------------------------------------------------------------
    def _generate_unique_id(self) -> str:
        """TikTok-style: lowercase, dots/underscores, optional trailing digits."""
        stem = self.rng.choice(USERNAME_STEMS)
        if self.rng.random() < 0.5:
            infix = self.rng.choice(USERNAME_INFIXES)
            suffix = self.rng.choice([
                self.rng.choice(USERNAME_STEMS),
                "".join(self.rng.choices(string.digits, k=self.rng.randint(1, 3))),
            ])
            stem = f"{stem}{infix}{suffix}"
        if self.rng.random() < 0.6:
            digits = "".join(self.rng.choices(string.digits, k=self.rng.randint(1, 4)))
            stem = f"{stem}{digits}"
        return stem

    def _generate_display_name(self) -> str:
        """Display names mirror real-life variety: Arabic, English, with diacritics, with emojis."""
        r = self.rng.random()
        if r < 0.40:
            name = self.rng.choice(ARABIC_FIRST_NAMES)
        elif r < 0.65:
            name = self.rng.choice(ARABIC_STYLED_NAMES)
        elif r < 0.90:
            name = self.rng.choice(ENGLISH_NAMES)
        else:
            base = self.rng.choice(ARABIC_FIRST_NAMES + ENGLISH_NAMES)
            name = f"{base} {self.rng.choice(NAME_EMOJIS)}"
        if self.rng.random() < 0.10:
            name = name + "." * self.rng.randint(1, 2)
        return name

    def _fake_snowflake_id(self) -> int:
        """19-digit ID resembling TikTok snowflake IDs (numeric only — not real)."""
        return self.rng.randint(6_000_000_000_000_000_000, 7_700_000_000_000_000_000)

    # ------------------------------------------------------------------
    # date / likes
    # ------------------------------------------------------------------
    def _generate_datetime(self) -> str:
        start, end = self.config.date_start, self.config.date_end
        delta_seconds = int((end - start).total_seconds())
        offset = self.rng.randint(0, delta_seconds)
        dt = start + timedelta(seconds=offset)
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    def _generate_likes(self, sentiment: str) -> int:
        """
        Heavy-tailed distribution matching real TikTok engagement.
        Most comments get under 100 likes; ~5% go viral with 1k-30k+.
        """
        if self.rng.random() < self.config.viral_probability:
            return int(self.np_rng.lognormal(mean=7.5, sigma=1.3))
        base_mean = {"negative": 3.2, "positive": 2.6, "neutral": 1.5}[sentiment]
        return max(0, int(self.np_rng.lognormal(mean=base_mean, sigma=1.2)))


# =============================================================================
# DEMO
# =============================================================================
if __name__ == "__main__":
    gen = DunkinSyntheticDataGenerator(seed=42)
    df = gen.generate(n_samples=500)

    print("OUTPUT COLUMNS:", list(df.columns))
    print()
    print(df.head(10).to_string(index=False))
    print()
    print("Shape:", df.shape)
    print()
    print("Likes describe:")
    print(df["Likes"].describe().round(1))
    print()
    print("Comment length describe:")
    print(df["Comment"].str.len().describe().round(1))

    raw, truth = gen.generate(n_samples=10, with_truth=True)
    print("\n=== Demo: with_truth=True ===")
    print("RAW (what an analyst sees):")
    print(raw[["Unique ID", "Likes", "Comment"]].head(5).to_string(index=False))
    print("\nTRUTH (oracle, separate — not in the raw data):")
    print(truth.head(5).to_string())
