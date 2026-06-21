#!/usr/bin/env python3
"""
Generate synthetic NER training data for FoodGuard food entity extraction.
Outputs spaCy-format training data to research/data/ner-training-data.json
and a summary HTML page to research/ner-training-data.html
"""

import json
import os
import random
from collections import Counter

random.seed(42)

def make_entry(text, entities_list):
    """Create a training entry with validated character offsets.
    entities_list: list of (substring, label) tuples.
    For duplicate substrings, finds subsequent occurrences.
    """
    ents = []
    used_positions = set()
    for substr, label in entities_list:
        start = 0
        while True:
            idx = text.find(substr, start)
            if idx == -1:
                raise ValueError(f"'{substr}' not found in '{text}' (start={start})")
            end = idx + len(substr)
            if idx not in used_positions:
                used_positions.add(idx)
                ents.append([idx, end, label])
                break
            start = idx + 1
    return [text, {"entities": ents}]

data = []

# ============================================================
# CATEGORY 1: Simple food mentions (500+ sentences)
# ============================================================

cat1 = [
    ("I ate rice and dal", [("rice", "FOOD"), ("dal", "FOOD")]),
    ("I had chicken biryani for dinner", [("chicken biryani", "FOOD")]),
    ("Made palak paneer today", [("palak paneer", "FOOD")]),
    ("I love eating pasta with garlic bread", [("pasta", "FOOD"), ("garlic bread", "FOOD")]),
    ("She cooked rajma and chawal", [("rajma", "FOOD"), ("chawal", "FOOD")]),
    ("Having dosa for breakfast", [("dosa", "FOOD")]),
    ("I want to eat pizza tonight", [("pizza", "FOOD")]),
    ("He ordered butter chicken", [("butter chicken", "FOOD")]),
    ("We made idli and sambar", [("idli", "FOOD"), ("sambar", "FOOD")]),
    ("I had roti with sabzi", [("roti", "FOOD"), ("sabzi", "FOOD")]),
    ("She prepared dal makhani", [("dal makhani", "FOOD")]),
    ("I ate a banana after lunch", [("banana", "FOOD")]),
    ("He loves paneer tikka", [("paneer tikka", "FOOD")]),
    ("We had aloo gobi for dinner", [("aloo gobi", "FOOD")]),
    ("I made upma this morning", [("upma", "FOOD")]),
    ("She served chole bhature", [("chole bhature", "FOOD")]),
    ("I had a bowl of oatmeal", [("oatmeal", "FOOD")]),
    ("He cooked fish curry", [("fish curry", "FOOD")]),
    ("We ate samosa at the stall", [("samosa", "FOOD")]),
    ("I prepared khichdi for dinner", [("khichdi", "FOOD")]),
    ("She made pav bhaji", [("pav bhaji", "FOOD")]),
    ("I had poha for breakfast", [("poha", "FOOD")]),
    ("He ate mutton curry", [("mutton curry", "FOOD")]),
    ("We had vada pav for snack", [("vada pav", "FOOD")]),
    ("I cooked dal tadka", [("dal tadka", "FOOD")]),
    ("She prepared paneer butter masala", [("paneer butter masala", "FOOD")]),
    ("I had chapati with dal", [("chapati", "FOOD"), ("dal", "FOOD")]),
    ("He made egg bhurji", [("egg bhurji", "FOOD")]),
    ("We ate pani puri at the market", [("pani puri", "FOOD")]),
    ("I had aloo paratha for breakfast", [("aloo paratha", "FOOD")]),
    ("She cooked chicken curry", [("chicken curry", "FOOD")]),
    ("I ate mango after dinner", [("mango", "FOOD")]),
    ("He prepared biryani", [("biryani", "FOOD")]),
    ("We had naan with dal", [("naan", "FOOD"), ("dal", "FOOD")]),
    ("I made masala dosa", [("masala dosa", "FOOD")]),
    ("She ate gulab jamun", [("gulab jamun", "FOOD")]),
    ("I had pulao for lunch", [("pulao", "FOOD")]),
    ("He cooked prawn masala", [("prawn masala", "FOOD")]),
    ("We ate chaat at the stall", [("chaat", "FOOD")]),
    ("I prepared rasam", [("rasam", "FOOD")]),
    ("She made kadhi pakora", [("kadhi pakora", "FOOD")]),
    ("I had jalebi as dessert", [("jalebi", "FOOD")]),
    ("He ate bhel puri", [("bhel puri", "FOOD")]),
    ("We cooked vegetable pulao", [("vegetable pulao", "FOOD")]),
    ("I had tandoori chicken", [("tandoori chicken", "FOOD")]),
    ("She prepared methi thepla", [("methi thepla", "FOOD")]),
    ("I ate rasgulla", [("rasgulla", "FOOD")]),
    ("He made dal fry", [("dal fry", "FOOD")]),
    ("We had baingan bharta", [("baingan bharta", "FOOD")]),
    ("I cooked mushroom masala", [("mushroom masala", "FOOD")]),
    ("She ate kachori", [("kachori", "FOOD")]),
    ("I had puri with aloo", [("puri", "FOOD"), ("aloo", "FOOD")]),
    ("He prepared chicken tikka", [("chicken tikka", "FOOD")]),
    ("We ate dhokla as snack", [("dhokla", "FOOD")]),
    ("I made paneer bhurji", [("paneer bhurji", "FOOD")]),
    ("She had uttapam for breakfast", [("uttapam", "FOOD")]),
    ("I ate apple after lunch", [("apple", "FOOD")]),
    ("He cooked keema", [("keema", "FOOD")]),
    ("We had pongal for breakfast", [("pongal", "FOOD")]),
    ("I prepared pesarattu", [("pesarattu", "FOOD")]),
    ("She made matar paneer", [("matar paneer", "FOOD")]),
    ("I had korma for dinner", [("korma", "FOOD")]),
    ("He ate pakora", [("pakora", "FOOD")]),
    ("We cooked malai kofta", [("malai kofta", "FOOD")]),
    ("I had shahi paneer", [("shahi paneer", "FOOD")]),
    ("She prepared mix veg", [("mix veg", "FOOD")]),
    ("I ate ladoo", [("ladoo", "FOOD")]),
    ("He made gobi manchurian", [("gobi manchurian", "FOOD")]),
    ("We had hakka noodles", [("hakka noodles", "FOOD")]),
    ("I cooked fried rice", [("fried rice", "FOOD")]),
    ("She ate spring rolls", [("spring rolls", "FOOD")]),
    ("I had momos for snack", [("momos", "FOOD")]),
    ("He prepared chilli chicken", [("chilli chicken", "FOOD")]),
    ("We ate manchow soup", [("manchow soup", "FOOD")]),
    ("I made sweet corn soup", [("sweet corn soup", "FOOD")]),
    ("She had paneer fried rice", [("paneer fried rice", "FOOD")]),
    ("I ate schezwan noodles", [("schezwan noodles", "FOOD")]),
    ("He cooked egg fried rice", [("egg fried rice", "FOOD")]),
    ("We had chow mein", [("chow mein", "FOOD")]),
    ("I prepared vegetable soup", [("vegetable soup", "FOOD")]),
    ("She made tomato soup", [("tomato soup", "FOOD")]),
    ("I had spaghetti for dinner", [("spaghetti", "FOOD")]),
    ("He ate a burger", [("burger", "FOOD")]),
    ("We had french fries", [("french fries", "FOOD")]),
    ("I cooked steak", [("steak", "FOOD")]),
    ("She ate a sandwich", [("sandwich", "FOOD")]),
    ("I had a wrap for lunch", [("wrap", "FOOD")]),
    ("He prepared tacos", [("tacos", "FOOD")]),
    ("We ate nachos", [("nachos", "FOOD")]),
    ("I made quesadilla", [("quesadilla", "FOOD")]),
    ("She had sushi for dinner", [("sushi", "FOOD")]),
    ("I ate ramen", [("ramen", "FOOD")]),
    ("He cooked pad thai", [("pad thai", "FOOD")]),
    ("We had dim sum", [("dim sum", "FOOD")]),
    ("I prepared hummus", [("hummus", "FOOD")]),
    ("She made falafel", [("falafel", "FOOD")]),
    ("I had shawarma", [("shawarma", "FOOD")]),
    ("He ate kebab", [("kebab", "FOOD")]),
    ("We cooked risotto", [("risotto", "FOOD")]),
    ("I had lasagna for dinner", [("lasagna", "FOOD")]),
    ("She prepared bruschetta", [("bruschetta", "FOOD")]),
    ("I ate rice, dal, and sabzi", [("rice", "FOOD"), ("dal", "FOOD"), ("sabzi", "FOOD")]),
    ("He had roti, paneer, and raita", [("roti", "FOOD"), ("paneer", "FOOD"), ("raita", "FOOD")]),
    ("We ate dosa, chutney, and sambar", [("dosa", "FOOD"), ("chutney", "FOOD"), ("sambar", "FOOD")]),
    ("She had paratha and pickle", [("paratha", "FOOD"), ("pickle", "FOOD")]),
    ("I cooked bhindi and arhar dal", [("bhindi", "FOOD"), ("arhar dal", "FOOD")]),
    ("He made omelette and toast", [("omelette", "FOOD"), ("toast", "FOOD")]),
    ("We ate salad and soup", [("salad", "FOOD"), ("soup", "FOOD")]),
    ("She had cereal and milk", [("cereal", "FOOD"), ("milk", "FOOD")]),
    ("I prepared kheer and halwa", [("kheer", "FOOD"), ("halwa", "FOOD")]),
    ("He cooked rajma and jeera rice", [("rajma", "FOOD"), ("jeera rice", "FOOD")]),
    ("We had paneer tikka and seekh kebab", [("paneer tikka", "FOOD"), ("seekh kebab", "FOOD")]),
    ("She ate papaya and watermelon", [("papaya", "FOOD"), ("watermelon", "FOOD")]),
    ("I had grapes and pomegranate", [("grapes", "FOOD"), ("pomegranate", "FOOD")]),
    ("He made aloo matar and roti", [("aloo matar", "FOOD"), ("roti", "FOOD")]),
    ("We cooked bhindi fry and rice", [("bhindi fry", "FOOD"), ("rice", "FOOD")]),
    ("I ate cucumber and carrot sticks", [("cucumber", "FOOD"), ("carrot sticks", "FOOD")]),
    ("She had yogurt and granola", [("yogurt", "FOOD"), ("granola", "FOOD")]),
    ("He prepared pancakes and syrup", [("pancakes", "FOOD"), ("syrup", "FOOD")]),
    ("We ate waffles and honey", [("waffles", "FOOD"), ("honey", "FOOD")]),
    ("I made scrambled eggs and bacon", [("scrambled eggs", "FOOD"), ("bacon", "FOOD")]),
    # Drinks
    ("I drank chai in the morning", [("chai", "DRINK")]),
    ("She had lassi after lunch", [("lassi", "DRINK")]),
    ("He ordered coffee", [("coffee", "DRINK")]),
    ("We drank nimbu pani", [("nimbu pani", "DRINK")]),
    ("I had green tea", [("green tea", "DRINK")]),
    ("She prepared masala chai", [("masala chai", "DRINK")]),
    ("He drank buttermilk", [("buttermilk", "DRINK")]),
    ("We had mango shake", [("mango shake", "DRINK")]),
    ("I ordered cold coffee", [("cold coffee", "DRINK")]),
    ("She drank orange juice", [("orange juice", "DRINK")]),
    ("He had coconut water", [("coconut water", "DRINK")]),
    ("We drank sugarcane juice", [("sugarcane juice", "DRINK")]),
    ("I prepared badam milk", [("badam milk", "DRINK")]),
    ("She had thandai", [("thandai", "DRINK")]),
    ("He drank jaljeera", [("jaljeera", "DRINK")]),
    ("We ordered aam panna", [("aam panna", "DRINK")]),
    ("I had filter coffee", [("filter coffee", "DRINK")]),
    ("She drank herbal tea", [("herbal tea", "DRINK")]),
    ("He had ginger ale", [("ginger ale", "DRINK")]),
    ("We drank lemonade", [("lemonade", "DRINK")]),
    # Mixed food + drink
    ("I had samosa with chai", [("samosa", "FOOD"), ("chai", "DRINK")]),
    ("She ate biscuits with tea", [("biscuits", "FOOD"), ("tea", "DRINK")]),
    ("He had paratha with lassi", [("paratha", "FOOD"), ("lassi", "DRINK")]),
    ("We ate cake with coffee", [("cake", "FOOD"), ("coffee", "DRINK")]),
    ("I had idli with filter coffee", [("idli", "FOOD"), ("filter coffee", "DRINK")]),
    ("She ate cookies with milk", [("cookies", "FOOD"), ("milk", "DRINK")]),
    ("He had poha with chai", [("poha", "FOOD"), ("chai", "DRINK")]),
    ("We ate pakora with masala chai", [("pakora", "FOOD"), ("masala chai", "DRINK")]),
    # Typo variants
    ("I had briyani for lunch", [("briyani", "FOOD")]),
    ("She made chapathi and dal", [("chapathi", "FOOD"), ("dal", "FOOD")]),
    ("He had daal with rice", [("daal", "FOOD"), ("rice", "FOOD")]),
    ("I cooked chicken do pyaza", [("chicken do pyaza", "FOOD")]),
    ("She prepared egg curry", [("egg curry", "FOOD")]),
    ("He ate onion bhaji", [("onion bhaji", "FOOD")]),
    ("I had lamb rogan josh", [("lamb rogan josh", "FOOD")]),
    ("We made dal palak", [("dal palak", "FOOD")]),
    ("She cooked dum aloo", [("dum aloo", "FOOD")]),
    ("I ate paneer do pyaza", [("paneer do pyaza", "FOOD")]),
    ("He had aloo tikki", [("aloo tikki", "FOOD")]),
    ("We prepared chicken korma", [("chicken korma", "FOOD")]),
    ("I made mixed vegetable curry", [("mixed vegetable curry", "FOOD")]),
    ("She ate potato chips", [("potato chips", "FOOD")]),
    ("He had chocolate cake", [("chocolate cake", "FOOD")]),
    ("I cooked lemon rice", [("lemon rice", "FOOD")]),
    ("We ate tamarind rice", [("tamarind rice", "FOOD")]),
    ("She made coconut rice", [("coconut rice", "FOOD")]),
    ("I had curd rice", [("curd rice", "FOOD")]),
    ("He prepared tomato rice", [("tomato rice", "FOOD")]),
    ("I ate ghee rice", [("ghee rice", "FOOD")]),
    ("She had mint rice", [("mint rice", "FOOD")]),
    ("He cooked sesame rice", [("sesame rice", "FOOD")]),
    ("We ate mango rice", [("mango rice", "FOOD")]),
    ("I made peanut rice", [("peanut rice", "FOOD")]),
    ("She prepared vangi bath", [("vangi bath", "FOOD")]),
    ("I had bisi bele bath", [("bisi bele bath", "FOOD")]),
    ("He ate chitranna", [("chitranna", "FOOD")]),
    ("We cooked puliyogare", [("puliyogare", "FOOD")]),
    ("I made bagara rice", [("bagara rice", "FOOD")]),
    ("She had jeera rice", [("jeera rice", "FOOD")]),
    ("He prepared kashmiri pulao", [("kashmiri pulao", "FOOD")]),
    ("I ate hyderabadi biryani", [("hyderabadi biryani", "FOOD")]),
    ("We had lucknowi biryani", [("lucknowi biryani", "FOOD")]),
    ("She made kolkata biryani", [("kolkata biryani", "FOOD")]),
    ("I had dindigul biryani", [("dindigul biryani", "FOOD")]),
    ("He cooked ambur biryani", [("ambur biryani", "FOOD")]),
    ("I ate malabar biryani", [("malabar biryani", "FOOD")]),
    ("She prepared thalassery biryani", [("thalassery biryani", "FOOD")]),
    ("He had sindhi biryani", [("sindhi biryani", "FOOD")]),
    ("We ate memoni biryani", [("memoni biryani", "FOOD")]),
    ("I made bohri biryani", [("bohri biryani", "FOOD")]),
    # Western
    ("I ate a caesar salad", [("caesar salad", "FOOD")]),
    ("She had fish and chips", [("fish and chips", "FOOD")]),
    ("He prepared beef stew", [("beef stew", "FOOD")]),
    ("We ate clam chowder", [("clam chowder", "FOOD")]),
    ("I had grilled cheese", [("grilled cheese", "FOOD")]),
    ("She made mac and cheese", [("mac and cheese", "FOOD")]),
    ("He ate chicken nuggets", [("chicken nuggets", "FOOD")]),
    ("We had mashed potatoes", [("mashed potatoes", "FOOD")]),
    ("I cooked roast chicken", [("roast chicken", "FOOD")]),
    ("She prepared shepherd pie", [("shepherd pie", "FOOD")]),
    ("I had croissant for breakfast", [("croissant", "FOOD")]),
    ("He ate bagel with cream cheese", [("bagel", "FOOD"), ("cream cheese", "FOOD")]),
    ("We had avocado toast", [("avocado toast", "FOOD")]),
    ("She made eggs benedict", [("eggs benedict", "FOOD")]),
    ("I ate a hot dog", [("hot dog", "FOOD")]),
    # Global
    ("I had pho for dinner", [("pho", "FOOD")]),
    ("She ate bibimbap", [("bibimbap", "FOOD")]),
    ("He prepared kimchi", [("kimchi", "FOOD")]),
    ("We had tempura", [("tempura", "FOOD")]),
    ("I ate gyoza", [("gyoza", "FOOD")]),
    ("She made tom yum soup", [("tom yum soup", "FOOD")]),
    ("He had green curry", [("green curry", "FOOD")]),
    ("We ate banh mi", [("banh mi", "FOOD")]),
    ("I prepared couscous", [("couscous", "FOOD")]),
    ("She had shakshuka", [("shakshuka", "FOOD")]),
    ("He ate churros", [("churros", "FOOD")]),
    ("We had empanadas", [("empanadas", "FOOD")]),
    ("I made ceviche", [("ceviche", "FOOD")]),
    ("She prepared paella", [("paella", "FOOD")]),
    ("I had tiramisu for dessert", [("tiramisu", "FOOD")]),
    ("She ate panna cotta", [("panna cotta", "FOOD")]),
    ("He made cannoli", [("cannoli", "FOOD")]),
    ("We had gelato", [("gelato", "FOOD")]),
    # Variants/typos
    ("I had briyani with raitha", [("briyani", "FOOD"), ("raitha", "FOOD")]),
    ("She made chapathi for dinner", [("chapathi", "FOOD")]),
    ("He ate daal chawal", [("daal chawal", "FOOD")]),
    ("I cooked biriyani today", [("biriyani", "FOOD")]),
    ("She prepared rotli and shaak", [("rotli", "FOOD"), ("shaak", "FOOD")]),
    ("I had puri bhaji", [("puri bhaji", "FOOD")]),
    ("He ate gobi paratha", [("gobi paratha", "FOOD")]),
    ("We made paneer parantha", [("paneer parantha", "FOOD")]),
    ("I had stuffed kulcha", [("stuffed kulcha", "FOOD")]),
    ("She prepared garlic naan", [("garlic naan", "FOOD")]),
    ("He ate roomali roti", [("roomali roti", "FOOD")]),
    ("I cooked missi roti", [("missi roti", "FOOD")]),
    ("We had makki di roti", [("makki di roti", "FOOD")]),
    ("She made sarson da saag", [("sarson da saag", "FOOD")]),
    ("I ate pinni", [("pinni", "FOOD")]),
    ("He had phirni", [("phirni", "FOOD")]),
    ("We prepared rabdi", [("rabdi", "FOOD")]),
    ("I made kulfi", [("kulfi", "FOOD")]),
    ("She ate rasmalai", [("rasmalai", "FOOD")]),
    ("He had sandesh", [("sandesh", "FOOD")]),
    ("I cooked mishti doi", [("mishti doi", "FOOD")]),
    ("We ate chamcham", [("chamcham", "FOOD")]),
    ("She had pantua", [("pantua", "FOOD")]),
    ("I made chum chum", [("chum chum", "FOOD")]),
    ("He prepared barfi", [("barfi", "FOOD")]),
    ("I ate kaju katli", [("kaju katli", "FOOD")]),
    ("She had mohanthal", [("mohanthal", "FOOD")]),
    ("He made mysore pak", [("mysore pak", "FOOD")]),
    ("We ate basundi", [("basundi", "FOOD")]),
    ("I prepared shrikhand", [("shrikhand", "FOOD")]),
    ("She had aamras", [("aamras", "FOOD")]),
    ("He ate chikki", [("chikki", "FOOD")]),
    ("I made gajak", [("gajak", "FOOD")]),
    ("We had rewdi", [("rewdi", "FOOD")]),
    ("She prepared til ladoo", [("til ladoo", "FOOD")]),
    ("I ate coconut ladoo", [("coconut ladoo", "FOOD")]),
    ("He had besan ladoo", [("besan ladoo", "FOOD")]),
    ("We made motichoor ladoo", [("motichoor ladoo", "FOOD")]),
    ("I prepared rava ladoo", [("rava ladoo", "FOOD")]),
    ("She ate boondi ladoo", [("boondi ladoo", "FOOD")]),
    ("I had gajar halwa", [("gajar halwa", "FOOD")]),
    ("He made moong dal halwa", [("moong dal halwa", "FOOD")]),
    ("We ate sooji halwa", [("sooji halwa", "FOOD")]),
    ("She prepared badam halwa", [("badam halwa", "FOOD")]),
    ("I had lauki halwa", [("lauki halwa", "FOOD")]),
    ("I ate beetroot halwa", [("beetroot halwa", "FOOD")]),
    ("He made atta halwa", [("atta halwa", "FOOD")]),
    ("I had dudhi halwa", [("dudhi halwa", "FOOD")]),
    ("She ate imarti", [("imarti", "FOOD")]),
    ("We had malpua", [("malpua", "FOOD")]),
    ("I made ghevar", [("ghevar", "FOOD")]),
    ("He prepared balushahi", [("balushahi", "FOOD")]),
    ("I had chiroti", [("chiroti", "FOOD")]),
    ("She ate sheer khurma", [("sheer khurma", "FOOD")]),
    ("He had seviyan", [("seviyan", "FOOD")]),
    ("We made payasam", [("payasam", "FOOD")]),
    ("I prepared ada pradhaman", [("ada pradhaman", "FOOD")]),
    ("She had pal payasam", [("pal payasam", "FOOD")]),
    ("He ate semiya payasam", [("semiya payasam", "FOOD")]),
    ("I made rice kheer", [("rice kheer", "FOOD")]),
    ("We had sabudana kheer", [("sabudana kheer", "FOOD")]),
    ("She prepared makhana kheer", [("makhana kheer", "FOOD")]),
    # More to reach 500
    ("I ate pav with bhaji", [("pav", "FOOD"), ("bhaji", "FOOD")]),
    ("She had misal pav", [("misal pav", "FOOD")]),
    ("He made thalipeeth", [("thalipeeth", "FOOD")]),
    ("We ate zunka bhakri", [("zunka bhakri", "FOOD")]),
    ("I had puran poli", [("puran poli", "FOOD")]),
    ("She prepared modak", [("modak", "FOOD")]),
    ("He ate ukadiche modak", [("ukadiche modak", "FOOD")]),
    ("I had shira", [("shira", "FOOD")]),
    ("We made sabudana vada", [("sabudana vada", "FOOD")]),
    ("She ate sabudana khichdi", [("sabudana khichdi", "FOOD")]),
    ("I prepared kanda poha", [("kanda poha", "FOOD")]),
    ("He had batata vada", [("batata vada", "FOOD")]),
    ("We ate dabeli", [("dabeli", "FOOD")]),
    ("She made sev puri", [("sev puri", "FOOD")]),
    ("I had ragda pattice", [("ragda pattice", "FOOD")]),
    ("He ate dahi puri", [("dahi puri", "FOOD")]),
    ("We prepared usal", [("usal", "FOOD")]),
    ("I made bharli vangi", [("bharli vangi", "FOOD")]),
    ("She had amti", [("amti", "FOOD")]),
    ("He ate pitla", [("pitla", "FOOD")]),
    ("I cooked koshimbir", [("koshimbir", "FOOD")]),
    ("We had masale bhaat", [("masale bhaat", "FOOD")]),
    ("She made alu wadi", [("alu wadi", "FOOD")]),
    ("I had kothimbir vadi", [("kothimbir vadi", "FOOD")]),
    ("He ate stuffed capsicum", [("stuffed capsicum", "FOOD")]),
    ("We prepared aloo bonda", [("aloo bonda", "FOOD")]),
    ("I made medu vada", [("medu vada", "FOOD")]),
    ("She had rava dosa", [("rava dosa", "FOOD")]),
    ("He ate set dosa", [("set dosa", "FOOD")]),
    ("We cooked neer dosa", [("neer dosa", "FOOD")]),
    ("I had appam", [("appam", "FOOD")]),
    ("She prepared puttu", [("puttu", "FOOD")]),
    ("He ate idiappam", [("idiappam", "FOOD")]),
    ("We had ada", [("ada", "FOOD")]),
    ("I made unniyappam", [("unniyappam", "FOOD")]),
    ("She ate nei appam", [("nei appam", "FOOD")]),
    ("He had kuzhi paniyaram", [("kuzhi paniyaram", "FOOD")]),
    ("We prepared paniyaram", [("paniyaram", "FOOD")]),
    ("I ate bonda", [("bonda", "FOOD")]),
    ("She had bajji", [("bajji", "FOOD")]),
    ("He made mirchi bajji", [("mirchi bajji", "FOOD")]),
    ("We ate aloo bajji", [("aloo bajji", "FOOD")]),
    ("I cooked onion pakoda", [("onion pakoda", "FOOD")]),
    ("She prepared palak pakoda", [("palak pakoda", "FOOD")]),
    ("I had bread pakoda", [("bread pakoda", "FOOD")]),
    ("He ate paneer pakoda", [("paneer pakoda", "FOOD")]),
    ("I made corn pakoda", [("corn pakoda", "FOOD")]),
    ("She had raw banana fry", [("raw banana fry", "FOOD")]),
    ("He ate vazhakkai fry", [("vazhakkai fry", "FOOD")]),
    ("We prepared plantain chips", [("plantain chips", "FOOD")]),
    ("I had banana chips", [("banana chips", "FOOD")]),
    ("She made jackfruit chips", [("jackfruit chips", "FOOD")]),
    ("He ate tapioca chips", [("tapioca chips", "FOOD")]),
    ("We had murukku", [("murukku", "FOOD")]),
    ("I made ribbon pakoda", [("ribbon pakoda", "FOOD")]),
    ("She prepared thattai", [("thattai", "FOOD")]),
    ("He ate seedai", [("seedai", "FOOD")]),
    ("We had adhirasam", [("adhirasam", "FOOD")]),
    ("I made kozhukattai", [("kozhukattai", "FOOD")]),
    ("She ate paal kozhukattai", [("paal kozhukattai", "FOOD")]),
    ("I had sakkarai pongal", [("sakkarai pongal", "FOOD")]),
    ("He prepared ven pongal", [("ven pongal", "FOOD")]),
    ("We made dosai", [("dosai", "FOOD")]),
    ("She ate idiyappam", [("idiyappam", "FOOD")]),
    ("I had string hoppers", [("string hoppers", "FOOD")]),
    ("He cooked kottu roti", [("kottu roti", "FOOD")]),
    ("I had lamb chops", [("lamb chops", "FOOD")]),
    ("She ate grilled salmon", [("grilled salmon", "FOOD")]),
    ("He prepared tuna steak", [("tuna steak", "FOOD")]),
    ("We had lobster bisque", [("lobster bisque", "FOOD")]),
    ("I made shrimp scampi", [("shrimp scampi", "FOOD")]),
    ("She ate crab cakes", [("crab cakes", "FOOD")]),
    ("He had oysters", [("oysters", "FOOD")]),
    ("We cooked mussels", [("mussels", "FOOD")]),
    ("I ate calamari", [("calamari", "FOOD")]),
    ("She had scallops", [("scallops", "FOOD")]),
    ("He prepared beef bourguignon", [("beef bourguignon", "FOOD")]),
    ("I made chicken marsala", [("chicken marsala", "FOOD")]),
    ("We ate veal piccata", [("veal piccata", "FOOD")]),
    ("She had duck confit", [("duck confit", "FOOD")]),
    ("I cooked lamb shanks", [("lamb shanks", "FOOD")]),
    ("He ate pork belly", [("pork belly", "FOOD")]),
    ("I had beef brisket", [("beef brisket", "FOOD")]),
    ("We made pulled pork", [("pulled pork", "FOOD")]),
    ("She prepared roasted turkey", [("roasted turkey", "FOOD")]),
    ("He ate chicken wings", [("chicken wings", "FOOD")]),
    ("I had onion rings", [("onion rings", "FOOD")]),
    ("We ate coleslaw", [("coleslaw", "FOOD")]),
    ("She had corn on the cob", [("corn on the cob", "FOOD")]),
    ("I made baked beans", [("baked beans", "FOOD")]),
    ("He prepared potato salad", [("potato salad", "FOOD")]),
    ("I had pasta primavera", [("pasta primavera", "FOOD")]),
    ("We ate fettuccine alfredo", [("fettuccine alfredo", "FOOD")]),
    ("She made penne arrabbiata", [("penne arrabbiata", "FOOD")]),
    ("He had ravioli", [("ravioli", "FOOD")]),
    ("I ate gnocchi", [("gnocchi", "FOOD")]),
    ("We prepared carbonara", [("carbonara", "FOOD")]),
    ("I had bolognese", [("bolognese", "FOOD")]),
    ("She ate minestrone", [("minestrone", "FOOD")]),
    ("He had focaccia", [("focaccia", "FOOD")]),
    ("We made ciabatta", [("ciabatta", "FOOD")]),
    ("I prepared calzone", [("calzone", "FOOD")]),
    ("She ate margherita pizza", [("margherita pizza", "FOOD")]),
    ("He had pepperoni pizza", [("pepperoni pizza", "FOOD")]),
    ("I ate a greek salad", [("greek salad", "FOOD")]),
    ("We had waldorf salad", [("waldorf salad", "FOOD")]),
    ("She made caprese salad", [("caprese salad", "FOOD")]),
    ("I had tabbouleh", [("tabbouleh", "FOOD")]),
    ("He ate baba ganoush", [("baba ganoush", "FOOD")]),
    ("We prepared dolma", [("dolma", "FOOD")]),
    ("She had moussaka", [("moussaka", "FOOD")]),
    ("I ate souvlaki", [("souvlaki", "FOOD")]),
    ("He made tzatziki", [("tzatziki", "FOOD")]),
    ("We had pita bread", [("pita bread", "FOOD")]),
    ("I cooked baklava", [("baklava", "FOOD")]),
    ("She ate kunafa", [("kunafa", "FOOD")]),
    ("He had mochi", [("mochi", "FOOD")]),
    ("We ate takoyaki", [("takoyaki", "FOOD")]),
    ("I prepared okonomiyaki", [("okonomiyaki", "FOOD")]),
    ("She had yakitori", [("yakitori", "FOOD")]),
    ("He ate tonkatsu", [("tonkatsu", "FOOD")]),
    ("I had udon noodles", [("udon noodles", "FOOD")]),
    ("We made soba noodles", [("soba noodles", "FOOD")]),
    ("She ate edamame", [("edamame", "FOOD")]),
    ("He had miso soup", [("miso soup", "FOOD")]),
    ("I prepared dumplings", [("dumplings", "FOOD")]),
    ("We ate wonton soup", [("wonton soup", "FOOD")]),
    ("She had kung pao chicken", [("kung pao chicken", "FOOD")]),
    ("He made mapo tofu", [("mapo tofu", "FOOD")]),
    ("I ate peking duck", [("peking duck", "FOOD")]),
    ("We had char siu", [("char siu", "FOOD")]),
    ("She prepared congee", [("congee", "FOOD")]),
    ("He ate baozi", [("baozi", "FOOD")]),
    ("I had jiaozi", [("jiaozi", "FOOD")]),
    ("We made spring onion pancakes", [("spring onion pancakes", "FOOD")]),
    ("She ate dan dan noodles", [("dan dan noodles", "FOOD")]),
    ("He had xiao long bao", [("xiao long bao", "FOOD")]),
    ("I ate satay", [("satay", "FOOD")]),
    ("We prepared rendang", [("rendang", "FOOD")]),
    ("She had nasi goreng", [("nasi goreng", "FOOD")]),
    ("He ate laksa", [("laksa", "FOOD")]),
    ("I cooked bulgogi", [("bulgogi", "FOOD")]),
    ("We had japchae", [("japchae", "FOOD")]),
    ("She ate tteokbokki", [("tteokbokki", "FOOD")]),
    ("He prepared kimbap", [("kimbap", "FOOD")]),
    ("I had samgyeopsal", [("samgyeopsal", "FOOD")]),
    ("We made jjigae", [("jjigae", "FOOD")]),
]

for text, ents in cat1:
    data.append(make_entry(text, ents))

cat1_count = len(data)

# ============================================================
# CATEGORY 2: Natural conversation style (500+ sentences)
# ============================================================

cat2 = [
    ("I'm thinking of having dosa with coconut chutney", [("dosa", "FOOD"), ("coconut chutney", "FOOD")]),
    ("Mom made rajma chawal and raita", [("rajma chawal", "FOOD"), ("raita", "FOOD")]),
    ("We ordered butter chicken and naan from the restaurant", [("butter chicken", "FOOD"), ("naan", "FOOD")]),
    ("Can I eat mango after curd rice?", [("mango", "FOOD"), ("curd rice", "FOOD")]),
    ("What should I have for dinner, biryani or pulao?", [("biryani", "FOOD"), ("pulao", "FOOD")]),
    ("Let me make some chai for everyone", [("chai", "DRINK")]),
    ("Do you want to try the paneer tikka here?", [("paneer tikka", "FOOD")]),
    ("I usually skip breakfast but today I had poha", [("poha", "FOOD")]),
    ("My grandmother makes the best dal makhani", [("dal makhani", "FOOD")]),
    ("The restaurant serves amazing tandoori chicken", [("tandoori chicken", "FOOD")]),
    ("I'm craving samosa right now", [("samosa", "FOOD")]),
    ("Should we order pizza or make pasta at home?", [("pizza", "FOOD"), ("pasta", "FOOD")]),
    ("The kids love eating chicken nuggets", [("chicken nuggets", "FOOD")]),
    ("I'll grab a coffee on my way to work", [("coffee", "DRINK")]),
    ("Do you prefer chai or green tea?", [("chai", "DRINK"), ("green tea", "DRINK")]),
    ("My friend recommended the butter naan here", [("butter naan", "FOOD")]),
    ("We should try making sushi at home sometime", [("sushi", "FOOD")]),
    ("I've been eating too much junk food lately", [("junk food", "FOOD")]),
    ("She always adds extra ghee to her dal", [("dal", "FOOD")]),
    ("The street food vendor makes great pani puri", [("pani puri", "FOOD")]),
    ("I don't feel like cooking, let's order biryani", [("biryani", "FOOD")]),
    ("Have you ever tried Japanese ramen?", [("ramen", "FOOD")]),
    ("My doctor told me to eat more salad", [("salad", "FOOD")]),
    ("We're planning to make chole bhature this weekend", [("chole bhature", "FOOD")]),
    ("The office canteen serves decent idli sambar", [("idli", "FOOD"), ("sambar", "FOOD")]),
    ("I stopped drinking cold drinks and switched to lassi", [("lassi", "DRINK")]),
    ("Can you pick up some bread and eggs from the store?", [("bread", "FOOD"), ("eggs", "FOOD")]),
    ("The wedding had an amazing spread of biryani and kebabs", [("biryani", "FOOD"), ("kebabs", "FOOD")]),
    ("I'm on a diet so I'll just have soup", [("soup", "FOOD")]),
    ("He prefers south Indian food like dosa and uttapam", [("dosa", "FOOD"), ("uttapam", "FOOD")]),
    ("Shall we have paratha or poha for breakfast?", [("paratha", "FOOD"), ("poha", "FOOD")]),
    ("The new cafe has excellent cold coffee", [("cold coffee", "DRINK")]),
    ("We ran out of milk, need to buy some", [("milk", "DRINK")]),
    ("I packed aloo paratha for lunch today", [("aloo paratha", "FOOD")]),
    ("Mom is making kheer for the festival", [("kheer", "FOOD")]),
    ("The dhaba serves really spicy chicken curry", [("chicken curry", "FOOD")]),
    ("I'll have masala chai with less sugar please", [("masala chai", "DRINK")]),
    ("We're ordering from the new Thai place, want pad thai?", [("pad thai", "FOOD")]),
    ("I'm not a fan of bitter gourd but I eat karela for health", [("karela", "FOOD")]),
    ("The mango season is here, let's make aam panna", [("aam panna", "DRINK")]),
    ("Could you pass the raita please?", [("raita", "FOOD")]),
    ("I think the dal needs more salt", [("dal", "FOOD")]),
    ("We should have upma for breakfast tomorrow", [("upma", "FOOD")]),
    ("The birthday cake was chocolate flavored", [("cake", "FOOD")]),
    ("I prefer filter coffee over instant coffee", [("filter coffee", "DRINK"), ("instant coffee", "DRINK")]),
    ("Let's make some nimbu pani, it's so hot today", [("nimbu pani", "DRINK")]),
    ("The mutton biryani at this place is famous", [("mutton biryani", "FOOD")]),
    ("I had the best paneer butter masala yesterday", [("paneer butter masala", "FOOD")]),
    ("We're going to the new Chinese restaurant for hakka noodles", [("hakka noodles", "FOOD")]),
    ("My trainer asked me to eat oatmeal for breakfast", [("oatmeal", "FOOD")]),
    ("The gulab jamun was too sweet for my taste", [("gulab jamun", "FOOD")]),
    ("I need my morning chai to start the day", [("chai", "DRINK")]),
    ("Shall I order some garlic naan with the curry?", [("garlic naan", "FOOD"), ("curry", "FOOD")]),
    ("She's vegetarian so she had palak paneer", [("palak paneer", "FOOD")]),
    ("The kids want ice cream after dinner", [("ice cream", "FOOD")]),
    ("I usually drink buttermilk after a heavy meal", [("buttermilk", "DRINK")]),
    ("We're making pav bhaji for the house party", [("pav bhaji", "FOOD")]),
    ("The hotel breakfast had idli, dosa, and upma", [("idli", "FOOD"), ("dosa", "FOOD"), ("upma", "FOOD")]),
    ("I tried making momos at home but they turned out okay", [("momos", "FOOD")]),
    ("Would you like some coconut water?", [("coconut water", "DRINK")]),
    ("The fish fry at this restaurant is amazing", [("fish fry", "FOOD")]),
    ("I'm thinking of trying the new shawarma place", [("shawarma", "FOOD")]),
    ("We always have dal chawal on Sundays", [("dal chawal", "FOOD")]),
    ("The wedding menu included paneer tikka and chicken malai tikka", [("paneer tikka", "FOOD"), ("chicken malai tikka", "FOOD")]),
    ("I skipped lunch and just had a banana", [("banana", "FOOD")]),
    ("She doesn't eat rice at night, only roti", [("rice", "FOOD"), ("roti", "FOOD")]),
    ("The canteen aloo gobi was decent today", [("aloo gobi", "FOOD")]),
    ("I brought khichdi for my sick friend", [("khichdi", "FOOD")]),
    ("We celebrated with rasmalai and gulab jamun", [("rasmalai", "FOOD"), ("gulab jamun", "FOOD")]),
    ("The office chai is terrible, I bring my own green tea", [("chai", "DRINK"), ("green tea", "DRINK")]),
    ("Do they have any vegan options like hummus or falafel?", [("hummus", "FOOD"), ("falafel", "FOOD")]),
    ("I'm allergic to peanuts so I can't eat pad thai", [("peanuts", "FOOD"), ("pad thai", "FOOD")]),
    ("The flight served awful pasta and stale bread", [("pasta", "FOOD"), ("bread", "FOOD")]),
    ("I promised to bring samosa for the team meeting", [("samosa", "FOOD")]),
    ("The evening snack was dhokla and jalebi", [("dhokla", "FOOD"), ("jalebi", "FOOD")]),
    ("Can you make egg bhurji with less oil?", [("egg bhurji", "FOOD")]),
    ("I heard the new bakery has great croissants", [("croissants", "FOOD")]),
    ("We had a potluck and I brought pulao", [("pulao", "FOOD")]),
    ("My neighbor gifted us some homemade pickle", [("pickle", "FOOD")]),
    ("The roadside vada pav is the best in Mumbai", [("vada pav", "FOOD")]),
    ("I'm switching to herbal tea for health reasons", [("herbal tea", "DRINK")]),
    ("The dal tadka at this dhaba is legendary", [("dal tadka", "FOOD")]),
    ("We're hosting a dinner and making biryani and raita", [("biryani", "FOOD"), ("raita", "FOOD")]),
    ("I want to learn how to make proper risotto", [("risotto", "FOOD")]),
    ("She brought homemade lemon rice for lunch", [("lemon rice", "FOOD")]),
    ("The party had amazing kebabs and tikkas", [("kebabs", "FOOD"), ("tikkas", "FOOD")]),
    ("I'm tired of eating sandwiches every day", [("sandwiches", "FOOD")]),
    ("We tried the new Mexican restaurant and had tacos", [("tacos", "FOOD")]),
    ("The college canteen poha is surprisingly good", [("poha", "FOOD")]),
    ("I make sure to drink lassi every afternoon", [("lassi", "DRINK")]),
    ("Can we stop for chai on the way?", [("chai", "DRINK")]),
    ("The train journey food was just rice and dal", [("rice", "FOOD"), ("dal", "FOOD")]),
    ("I'm going to try making sourdough bread at home", [("sourdough bread", "FOOD")]),
    ("She got me chocolate pastry for my birthday", [("chocolate pastry", "FOOD")]),
    ("We need to buy vegetables for the sabzi", [("sabzi", "FOOD")]),
    ("The hotel serves complimentary breakfast with toast and eggs", [("toast", "FOOD"), ("eggs", "FOOD")]),
    ("I love the way my mom makes aloo gobi", [("aloo gobi", "FOOD")]),
    ("The new juice bar has amazing sugarcane juice", [("sugarcane juice", "DRINK")]),
    ("We decided to have chaat for the evening snack", [("chaat", "FOOD")]),
    ("I always add curd to my rice", [("curd", "FOOD"), ("rice", "FOOD")]),
    ("She ordered a mango shake from the stall", [("mango shake", "DRINK")]),
    # Planning and future tense
    ("I will make fish curry tomorrow", [("fish curry", "FOOD")]),
    ("We plan to cook mutton curry this weekend", [("mutton curry", "FOOD")]),
    ("I'm going to order fried rice tonight", [("fried rice", "FOOD")]),
    ("She wants to try the new burger place", [("burger", "FOOD")]),
    ("Tomorrow I'll have oats for breakfast", [("oats", "FOOD")]),
    ("We should get some jalebis from the sweet shop", [("jalebis", "FOOD")]),
    ("I'm planning to make rajma chawal on Sunday", [("rajma chawal", "FOOD")]),
    ("Let's cook dal fry and jeera rice for dinner", [("dal fry", "FOOD"), ("jeera rice", "FOOD")]),
    ("I think I'll have a light dinner, just some khichdi", [("khichdi", "FOOD")]),
    ("We need to order the birthday cake today", [("cake", "FOOD")]),
    # Past tense experiences
    ("Yesterday I ate the most delicious pani puri", [("pani puri", "FOOD")]),
    ("Last night we had amazing lamb rogan josh", [("lamb rogan josh", "FOOD")]),
    ("I tried sushi for the first time last week", [("sushi", "FOOD")]),
    ("We went to the new Italian place and had lasagna", [("lasagna", "FOOD")]),
    ("The dosa I had this morning was perfectly crispy", [("dosa", "FOOD")]),
    ("She baked brownies last night", [("brownies", "FOOD")]),
    ("We enjoyed malai kofta at the Mughal restaurant", [("malai kofta", "FOOD")]),
    ("I ate too many samosas at the party", [("samosas", "FOOD")]),
    ("The ramen we had in Tokyo was unforgettable", [("ramen", "FOOD")]),
    ("I finished the leftover biryani for lunch", [("biryani", "FOOD")]),
    # Questions
    ("What goes well with paratha?", [("paratha", "FOOD")]),
    ("Is it okay to have curd rice at night?", [("curd rice", "FOOD")]),
    ("How do you make perfect idli at home?", [("idli", "FOOD")]),
    ("Where can I find good chole bhature nearby?", [("chole bhature", "FOOD")]),
    ("Which is healthier, poha or upma?", [("poha", "FOOD"), ("upma", "FOOD")]),
    ("Have you tried the biryani from this place?", [("biryani", "FOOD")]),
    ("What's the recipe for dal makhani?", [("dal makhani", "FOOD")]),
    ("Should I pair naan or rice with the curry?", [("naan", "FOOD"), ("rice", "FOOD"), ("curry", "FOOD")]),
    ("Do you know how to make rasmalai?", [("rasmalai", "FOOD")]),
    ("Can you recommend a good place for dosa?", [("dosa", "FOOD")]),
    # Emotional/descriptive
    ("I absolutely love mom's rajma", [("rajma", "FOOD")]),
    ("Nothing beats a hot bowl of soup on a cold day", [("soup", "FOOD")]),
    ("The aroma of biryani cooking is heavenly", [("biryani", "FOOD")]),
    ("I miss the street food chaat from Delhi", [("chaat", "FOOD")]),
    ("Grandma's kheer is the best I've ever tasted", [("kheer", "FOOD")]),
    ("The paneer was so soft and creamy", [("paneer", "FOOD")]),
    ("I can't resist fresh jalebi from the halwai", [("jalebi", "FOOD")]),
    ("The filter coffee at this cafe is outstanding", [("filter coffee", "DRINK")]),
    ("I'm obsessed with this restaurant's butter chicken", [("butter chicken", "FOOD")]),
    ("The naan here is fresh out of the tandoor", [("naan", "FOOD")]),
    # Dietary discussions
    ("I'm trying to reduce my rice intake", [("rice", "FOOD")]),
    ("She switched from regular chai to green tea", [("chai", "DRINK"), ("green tea", "DRINK")]),
    ("I eat dal every day for protein", [("dal", "FOOD")]),
    ("He avoids fried food like pakora and samosa", [("pakora", "FOOD"), ("samosa", "FOOD")]),
    ("I've started having oatmeal instead of paratha", [("oatmeal", "FOOD"), ("paratha", "FOOD")]),
    ("She replaced white rice with brown rice", [("white rice", "FOOD"), ("brown rice", "FOOD")]),
    ("I drink coconut water after my workout", [("coconut water", "DRINK")]),
    ("He eats a banana before going to the gym", [("banana", "FOOD")]),
    ("We eat salad as a starter before every meal", [("salad", "FOOD")]),
    ("I've cut down on sugar in my chai", [("chai", "DRINK")]),
    # With context
    ("After the movie we went for chaat and golgappa", [("chaat", "FOOD"), ("golgappa", "FOOD")]),
    ("The flight delay meant we survived on biscuits and water", [("biscuits", "FOOD")]),
    ("During the road trip we stopped for chai and vada pav", [("chai", "DRINK"), ("vada pav", "FOOD")]),
    ("The monsoon evening called for pakora and chai", [("pakora", "FOOD"), ("chai", "DRINK")]),
    ("At the cricket match I had a hot dog and cold coffee", [("hot dog", "FOOD"), ("cold coffee", "DRINK")]),
    ("The temple prasad included pongal and payasam", [("pongal", "FOOD"), ("payasam", "FOOD")]),
    ("At the family reunion we had a feast with biryani and korma", [("biryani", "FOOD"), ("korma", "FOOD")]),
    ("The Holi party had thandai and gujiya", [("thandai", "DRINK"), ("gujiya", "FOOD")]),
    ("During Navratri I eat only sabudana khichdi and fruits", [("sabudana khichdi", "FOOD"), ("fruits", "FOOD")]),
    ("The Diwali sweets box had kaju katli and ladoo", [("kaju katli", "FOOD"), ("ladoo", "FOOD")]),
    ("The picnic lunch was sandwiches and lemonade", [("sandwiches", "FOOD"), ("lemonade", "DRINK")]),
    ("We had dinner at the hotel, the dal was bland", [("dal", "FOOD")]),
    ("The breakfast buffet had everything from dosa to pancakes", [("dosa", "FOOD"), ("pancakes", "FOOD")]),
    ("I picked up some gulab jamun from the sweet shop", [("gulab jamun", "FOOD")]),
    ("She sent me a picture of her homemade pizza", [("pizza", "FOOD")]),
    ("The lunch box had chapati, sabzi, and pickle", [("chapati", "FOOD"), ("sabzi", "FOOD"), ("pickle", "FOOD")]),
    ("I'm ordering from Swiggy, want some biryani?", [("biryani", "FOOD")]),
    ("The tea stall near the station has the best chai", [("chai", "DRINK")]),
    ("We skipped dessert but couldn't resist the kulfi", [("kulfi", "FOOD")]),
    ("I brought dabba with rice and sambar today", [("rice", "FOOD"), ("sambar", "FOOD")]),
    # More natural conversations
    ("Hey, want to grab some momos after class?", [("momos", "FOOD")]),
    ("I can't eat anything spicy, just give me curd rice", [("curd rice", "FOOD")]),
    ("The weekend brunch had eggs benedict and mimosas", [("eggs benedict", "FOOD"), ("mimosas", "DRINK")]),
    ("I'm making chicken biryani for the guests tonight", [("chicken biryani", "FOOD")]),
    ("Feeling lazy, might just make maggi for dinner", [("maggi", "FOOD")]),
    ("The hospital food was just plain khichdi and dal", [("khichdi", "FOOD"), ("dal", "FOOD")]),
    ("I ate too much cake at the party and feel sick", [("cake", "FOOD")]),
    ("She's learning to make authentic Italian pasta from scratch", [("pasta", "FOOD")]),
    ("The tiffin service delivers roti and sabzi daily", [("roti", "FOOD"), ("sabzi", "FOOD")]),
    ("I had a terrible coffee at the airport lounge", [("coffee", "DRINK")]),
    ("We discovered an amazing place for pav bhaji in Pune", [("pav bhaji", "FOOD")]),
    ("My roommate cooks the worst maggi I've ever tasted", [("maggi", "FOOD")]),
    ("The baby loves mashed banana and cereal", [("banana", "FOOD"), ("cereal", "FOOD")]),
    ("I need to eat something light, maybe just toast and jam", [("toast", "FOOD"), ("jam", "FOOD")]),
    ("The potluck was great, someone brought amazing biryani", [("biryani", "FOOD")]),
    ("We had masala dosa at the old Udupi restaurant", [("masala dosa", "FOOD")]),
    ("I accidentally added too much salt to the sambar", [("sambar", "FOOD")]),
    ("The street vendor's bhel puri is the best in town", [("bhel puri", "FOOD")]),
    ("Can you get some paneer from the market?", [("paneer", "FOOD")]),
    ("I'm fasting today, will only have fruit and water", [("fruit", "FOOD")]),
    ("The conference lunch was pathetic, just sandwiches and juice", [("sandwiches", "FOOD"), ("juice", "DRINK")]),
    ("She makes amazing gajar halwa during winters", [("gajar halwa", "FOOD")]),
    ("The restaurant ran out of naan so we had roti instead", [("naan", "FOOD"), ("roti", "FOOD")]),
    ("I prefer my omelette without onions", [("omelette", "FOOD")]),
    ("We shared a thali and it had everything from dal to dessert", [("thali", "FOOD"), ("dal", "FOOD")]),
    ("The midnight cravings led me to make maggi and chai", [("maggi", "FOOD"), ("chai", "DRINK")]),
    ("I brought fruits and yogurt as a healthy snack", [("fruits", "FOOD"), ("yogurt", "FOOD")]),
    ("We celebrated with champagne and cake", [("champagne", "DRINK"), ("cake", "FOOD")]),
    ("The food court had options from biryani to burgers", [("biryani", "FOOD"), ("burgers", "FOOD")]),
    ("I'm craving something sweet, maybe rasgulla", [("rasgulla", "FOOD")]),
    ("She drinks jaljeera every summer", [("jaljeera", "DRINK")]),
    ("The caterer served paneer kathi roll and egg roll", [("paneer kathi roll", "FOOD"), ("egg roll", "FOOD")]),
    ("I had an amazing smoothie bowl for breakfast", [("smoothie bowl", "FOOD")]),
    ("We ordered chicken fried rice and manchurian for the group", [("chicken fried rice", "FOOD"), ("manchurian", "FOOD")]),
    ("The dabba wala brought late today so I ate canteen dal chawal", [("dal chawal", "FOOD")]),
    ("I feel like having something tangy, maybe chaat", [("chaat", "FOOD")]),
    ("She's been obsessed with acai bowls lately", [("acai bowls", "FOOD")]),
    ("We always order extra garlic naan with our curries", [("garlic naan", "FOOD"), ("curries", "FOOD")]),
    ("The vending machine only has chips and chocolate", [("chips", "FOOD"), ("chocolate", "FOOD")]),
    ("I'm making tomato rasam for the cold", [("tomato rasam", "FOOD")]),
    ("The kids refused to eat the dal and asked for pasta", [("dal", "FOOD"), ("pasta", "FOOD")]),
    ("I had badam milk before bed last night", [("badam milk", "DRINK")]),
    ("We tried the viral dalgona coffee recipe", [("dalgona coffee", "DRINK")]),
    ("The exam stress made me eat two plates of momos", [("momos", "FOOD")]),
    ("I'm going vegan so no more paneer or ghee", [("paneer", "FOOD"), ("ghee", "FOOD")]),
    ("She packed idli and chutney for the train journey", [("idli", "FOOD"), ("chutney", "FOOD")]),
    ("The hostel mess served inedible rajma", [("rajma", "FOOD")]),
    ("I found a great recipe for Thai green curry", [("Thai green curry", "FOOD")]),
    ("We ordered pepperoni pizza and garlic bread for movie night", [("pepperoni pizza", "FOOD"), ("garlic bread", "FOOD")]),
    ("The Iftar spread had dates, samosa, and haleem", [("dates", "FOOD"), ("samosa", "FOOD"), ("haleem", "FOOD")]),
    ("I had black coffee and a croissant at the cafe", [("black coffee", "DRINK"), ("croissant", "FOOD")]),
    ("She's allergic to gluten so she can't eat roti or naan", [("roti", "FOOD"), ("naan", "FOOD")]),
    ("The baby's first solid food was mashed rice and dal", [("rice", "FOOD"), ("dal", "FOOD")]),
    ("I love how the aunty next door makes her sambar", [("sambar", "FOOD")]),
    ("We had an amazing brunch with pancakes and orange juice", [("pancakes", "FOOD"), ("orange juice", "DRINK")]),
    ("The dinner party menu includes soup, salad, and pasta", [("soup", "FOOD"), ("salad", "FOOD"), ("pasta", "FOOD")]),
    ("I stopped eating white bread and switched to multigrain", [("white bread", "FOOD"), ("multigrain", "FOOD")]),
    ("He always has two rotis with his dal", [("rotis", "FOOD"), ("dal", "FOOD")]),
    ("The festival stall had cotton candy and popcorn", [("cotton candy", "FOOD"), ("popcorn", "FOOD")]),
    ("I'm making pudina chutney for the evening snacks", [("pudina chutney", "FOOD")]),
    ("We had kulfi falooda at the famous ice cream parlor", [("kulfi falooda", "FOOD")]),
    ("The catering order includes 50 plates of biryani", [("biryani", "FOOD")]),
    ("I eat a handful of almonds every morning", [("almonds", "FOOD")]),
    ("She prepared achar with raw mangoes", [("achar", "FOOD"), ("raw mangoes", "FOOD")]),
    ("The temple served prasadam with pongal and vadai", [("pongal", "FOOD"), ("vadai", "FOOD")]),
]

for text, ents in cat2:
    data.append(make_entry(text, ents))

cat2_count = len(data) - cat1_count

# ============================================================
# CATEGORY 3: Indian regional food names (500+ sentences)
# ============================================================

cat3 = [
    # Tamil
    ("I had thayir sadam for lunch", [("thayir sadam", "FOOD")]),
    ("She made sambar sadam today", [("sambar sadam", "FOOD")]),
    ("He ate rasam sadam with appalam", [("rasam sadam", "FOOD"), ("appalam", "FOOD")]),
    ("We had kuzhambu with rice", [("kuzhambu", "FOOD"), ("rice", "FOOD")]),
    ("I prepared vazhakkai poriyal", [("vazhakkai poriyal", "FOOD")]),
    ("She cooked kootu for dinner", [("kootu", "FOOD")]),
    ("He had aviyal with rice", [("aviyal", "FOOD"), ("rice", "FOOD")]),
    ("We ate sundal at the temple", [("sundal", "FOOD")]),
    ("I made thakkali sadam", [("thakkali sadam", "FOOD")]),
    ("She prepared ellu sadam", [("ellu sadam", "FOOD")]),
    ("He had milagu sadam", [("milagu sadam", "FOOD")]),
    ("We ate uppu sadam", [("uppu sadam", "FOOD")]),
    ("I cooked manga sadam", [("manga sadam", "FOOD")]),
    ("She made puli sadam", [("puli sadam", "FOOD")]),
    ("He had vengaya sambar", [("vengaya sambar", "FOOD")]),
    ("We prepared murungakkai sambar", [("murungakkai sambar", "FOOD")]),
    ("I ate paruppu usili", [("paruppu usili", "FOOD")]),
    ("She had keerai masiyal", [("keerai masiyal", "FOOD")]),
    ("He made karunai kizhangu roast", [("karunai kizhangu roast", "FOOD")]),
    ("We cooked senai varuval", [("senai varuval", "FOOD")]),
    ("I had kozhi varuval", [("kozhi varuval", "FOOD")]),
    ("She ate meen kulambu", [("meen kulambu", "FOOD")]),
    ("He prepared meen varuval", [("meen varuval", "FOOD")]),
    ("We had nandu kulambu", [("nandu kulambu", "FOOD")]),
    ("I made eral kulambu", [("eral kulambu", "FOOD")]),
    ("She cooked mutton kuzhambu", [("mutton kuzhambu", "FOOD")]),
    ("He had kara kuzhambu", [("kara kuzhambu", "FOOD")]),
    ("We ate vathal kuzhambu", [("vathal kuzhambu", "FOOD")]),
    ("I prepared more kuzhambu", [("more kuzhambu", "FOOD")]),
    ("She made theeyal", [("theeyal", "FOOD")]),
    ("He had olan", [("olan", "FOOD")]),
    ("We ate ada pradhaman for dessert", [("ada pradhaman", "FOOD")]),
    ("I made payasam for the festival", [("payasam", "FOOD")]),
    ("She prepared pal payasam", [("pal payasam", "FOOD")]),
    ("He had paruppu payasam", [("paruppu payasam", "FOOD")]),
    ("We ate sakkarai pongal at the temple", [("sakkarai pongal", "FOOD")]),
    ("I had ven pongal with coconut chutney", [("ven pongal", "FOOD"), ("coconut chutney", "FOOD")]),
    ("She made filter kaapi for everyone", [("filter kaapi", "DRINK")]),
    ("He drank paneer soda", [("paneer soda", "DRINK")]),
    ("We had nannari sarbath", [("nannari sarbath", "DRINK")]),
    ("I drank jigarthanda", [("jigarthanda", "DRINK")]),
    ("She had rose milk", [("rose milk", "DRINK")]),
    ("He ate kothu parotta with salna", [("kothu parotta", "FOOD"), ("salna", "FOOD")]),
    ("We had parotta with chicken curry", [("parotta", "FOOD"), ("chicken curry", "FOOD")]),
    ("I made mutton chukka", [("mutton chukka", "FOOD")]),
    ("She ate chicken 65", [("chicken 65", "FOOD")]),
    ("He prepared kola urundai", [("kola urundai", "FOOD")]),
    ("We had atho for evening snack", [("atho", "FOOD")]),
    ("I ate bajji and bonda at the tea stall", [("bajji", "FOOD"), ("bonda", "FOOD")]),
    ("She made thattai and murukku", [("thattai", "FOOD"), ("murukku", "FOOD")]),

    # Telugu
    ("I had pesarattu for breakfast", [("pesarattu", "FOOD")]),
    ("She made majjiga pulusu", [("majjiga pulusu", "FOOD")]),
    ("He ate gongura pachadi with rice", [("gongura pachadi", "FOOD"), ("rice", "FOOD")]),
    ("We had gutti vankaya kura", [("gutti vankaya kura", "FOOD")]),
    ("I prepared pappu with rice", [("pappu", "FOOD"), ("rice", "FOOD")]),
    ("She cooked pulusu for lunch", [("pulusu", "FOOD")]),
    ("He had charu with rice", [("charu", "FOOD"), ("rice", "FOOD")]),
    ("We ate dondakaya fry", [("dondakaya fry", "FOOD")]),
    ("I made bendakaya pulusu", [("bendakaya pulusu", "FOOD")]),
    ("She prepared vankaya pachadi", [("vankaya pachadi", "FOOD")]),
    ("He had dosakaya pappu", [("dosakaya pappu", "FOOD")]),
    ("We cooked tomato pappu", [("tomato pappu", "FOOD")]),
    ("I ate natu kodi pulusu", [("natu kodi pulusu", "FOOD")]),
    ("She made royyala iguru", [("royyala iguru", "FOOD")]),
    ("He had chepa pulusu", [("chepa pulusu", "FOOD")]),
    ("We prepared mamsam kura", [("mamsam kura", "FOOD")]),
    ("I ate bobbatlu for the festival", [("bobbatlu", "FOOD")]),
    ("She made pulihora", [("pulihora", "FOOD")]),
    ("He had pootharekulu as sweet", [("pootharekulu", "FOOD")]),
    ("We ate ariselu", [("ariselu", "FOOD")]),
    ("I made garelu for breakfast", [("garelu", "FOOD")]),
    ("She prepared sunnundalu", [("sunnundalu", "FOOD")]),
    ("He had bellam paramannam", [("bellam paramannam", "FOOD")]),
    ("We ate gavvalu", [("gavvalu", "FOOD")]),
    ("I made sarva pindi", [("sarva pindi", "FOOD")]),
    ("She had jonna rotte with natu kodi", [("jonna rotte", "FOOD"), ("natu kodi", "FOOD")]),
    ("He ate ragi sangati", [("ragi sangati", "FOOD")]),
    ("We drank majjiga after lunch", [("majjiga", "DRINK")]),
    ("I had panakam at the temple", [("panakam", "DRINK")]),

    # Bengali
    ("I had kosha mangsho Bengali style", [("kosha mangsho", "FOOD")]),
    ("She made luchi and alur dom", [("luchi", "FOOD"), ("alur dom", "FOOD")]),
    ("He ate ilish maach bhaja", [("ilish maach bhaja", "FOOD")]),
    ("We had chingri malai curry", [("chingri malai curry", "FOOD")]),
    ("I prepared aloo posto", [("aloo posto", "FOOD")]),
    ("She cooked shorshe ilish", [("shorshe ilish", "FOOD")]),
    ("He had doi maach", [("doi maach", "FOOD")]),
    ("We ate macher jhol for lunch", [("macher jhol", "FOOD")]),
    ("I made begun bhaja", [("begun bhaja", "FOOD")]),
    ("She prepared kumror chakka", [("kumror chakka", "FOOD")]),
    ("He had mochar ghonto", [("mochar ghonto", "FOOD")]),
    ("We cooked chholar dal", [("chholar dal", "FOOD")]),
    ("I ate bhapa doi as dessert", [("bhapa doi", "FOOD")]),
    ("She made patishapta", [("patishapta", "FOOD")]),
    ("He had pitha for snack", [("pitha", "FOOD")]),
    ("We prepared jhal muri", [("jhal muri", "FOOD")]),
    ("I ate ghugni with puffed rice", [("ghugni", "FOOD"), ("puffed rice", "FOOD")]),
    ("She made sukto for dinner", [("sukto", "FOOD")]),
    ("He had shukto with rice", [("shukto", "FOOD"), ("rice", "FOOD")]),
    ("We ate kathi roll from the stall", [("kathi roll", "FOOD")]),
    ("I had rosogolla for dessert", [("rosogolla", "FOOD")]),
    ("She prepared mishti doi", [("mishti doi", "FOOD")]),
    ("He ate sondesh", [("sondesh", "FOOD")]),
    ("We had payesh", [("payesh", "FOOD")]),
    ("I made narkel naru", [("narkel naru", "FOOD")]),
    ("She ate langcha", [("langcha", "FOOD")]),
    ("He had chanar jilapi", [("chanar jilapi", "FOOD")]),
    ("We prepared dudh puli", [("dudh puli", "FOOD")]),
    ("I ate chitrakoot", [("chitrakoot", "FOOD")]),
    ("She had kheer kadam", [("kheer kadam", "FOOD")]),

    # Gujarati
    ("I had dhokla and khandvi for breakfast", [("dhokla", "FOOD"), ("khandvi", "FOOD")]),
    ("She made undhiyu for the festival", [("undhiyu", "FOOD")]),
    ("He ate thepla with pickle", [("thepla", "FOOD"), ("pickle", "FOOD")]),
    ("We had handvo for snack", [("handvo", "FOOD")]),
    ("I prepared sev tameta nu shaak", [("sev tameta nu shaak", "FOOD")]),
    ("She cooked ringan no olo", [("ringan no olo", "FOOD")]),
    ("He had dal dhokli for lunch", [("dal dhokli", "FOOD")]),
    ("We ate fafda with jalebi", [("fafda", "FOOD"), ("jalebi", "FOOD")]),
    ("I made srikhand with pooris", [("srikhand", "FOOD"), ("pooris", "FOOD")]),
    ("She prepared khakhra as snack", [("khakhra", "FOOD")]),
    ("He had mohanthaal", [("mohanthaal", "FOOD")]),
    ("We ate gathiya", [("gathiya", "FOOD")]),
    ("I made ghooghra for Diwali", [("ghooghra", "FOOD")]),
    ("She prepared basundi", [("basundi", "FOOD")]),
    ("He had dabeli from the stall", [("dabeli", "FOOD")]),
    ("We ate muthia", [("muthia", "FOOD")]),
    ("I made patra", [("patra", "FOOD")]),
    ("She had kakdi nu raita", [("kakdi nu raita", "FOOD")]),
    ("He ate lilva kachori", [("lilva kachori", "FOOD")]),
    ("We prepared methi na gota", [("methi na gota", "FOOD")]),

    # Maharashtrian
    ("I had thalipeeth with loncha", [("thalipeeth", "FOOD"), ("loncha", "FOOD")]),
    ("She made zunka bhakri for dinner", [("zunka bhakri", "FOOD")]),
    ("He ate puran poli", [("puran poli", "FOOD")]),
    ("We had sol kadhi with rice", [("sol kadhi", "DRINK"), ("rice", "FOOD")]),
    ("I prepared bharli vangi", [("bharli vangi", "FOOD")]),
    ("She cooked usal pav", [("usal pav", "FOOD")]),
    ("He had batata bhaji", [("batata bhaji", "FOOD")]),
    ("We ate misal pav from the famous shop", [("misal pav", "FOOD")]),
    ("I made kothimbir vadi", [("kothimbir vadi", "FOOD")]),
    ("She prepared matki usal", [("matki usal", "FOOD")]),
    ("He had pithla bhakri", [("pithla bhakri", "FOOD")]),
    ("We ate modak for Ganesh Chaturthi", [("modak", "FOOD")]),
    ("I made shrikhand with pooris for dessert", [("shrikhand", "FOOD"), ("pooris", "FOOD")]),
    ("She had ukdiche modak", [("ukdiche modak", "FOOD")]),
    ("He ate sabudana vada with green chutney", [("sabudana vada", "FOOD"), ("green chutney", "FOOD")]),
    ("We prepared kombdi vade", [("kombdi vade", "FOOD")]),
    ("I had kolhapuri chicken", [("kolhapuri chicken", "FOOD")]),
    ("She made tambda rassa", [("tambda rassa", "FOOD")]),
    ("He had pandhra rassa", [("pandhra rassa", "FOOD")]),
    ("We ate bharleli vangi", [("bharleli vangi", "FOOD")]),

    # Kerala
    ("I had appam with stew", [("appam", "FOOD"), ("stew", "FOOD")]),
    ("She made puttu and kadala curry", [("puttu", "FOOD"), ("kadala curry", "FOOD")]),
    ("He ate Kerala parotta with beef fry", [("Kerala parotta", "FOOD"), ("beef fry", "FOOD")]),
    ("We had avial for onam sadhya", [("avial", "FOOD")]),
    ("I prepared thoran for lunch", [("thoran", "FOOD")]),
    ("She cooked meen moilee", [("meen moilee", "FOOD")]),
    ("He had karimeen fry", [("karimeen fry", "FOOD")]),
    ("We ate erissery with rice", [("erissery", "FOOD"), ("rice", "FOOD")]),
    ("I made palada payasam", [("palada payasam", "FOOD")]),
    ("She prepared unni appam", [("unni appam", "FOOD")]),
    ("He had kappa and meen curry", [("kappa", "FOOD"), ("meen curry", "FOOD")]),
    ("We ate idiappam with egg curry", [("idiappam", "FOOD"), ("egg curry", "FOOD")]),
    ("I made pathiri with chicken stew", [("pathiri", "FOOD"), ("chicken stew", "FOOD")]),
    ("She had nei choru with chicken", [("nei choru", "FOOD"), ("chicken", "FOOD")]),
    ("He ate pazham pori for tea time", [("pazham pori", "FOOD")]),
    ("We prepared olan for the sadhya", [("olan", "FOOD")]),
    ("I had sambar with ada", [("sambar", "FOOD"), ("ada", "FOOD")]),
    ("She made kootu curry", [("kootu curry", "FOOD")]),
    ("He had naadan kozhi curry", [("naadan kozhi curry", "FOOD")]),
    ("We ate malabar biriyani", [("malabar biriyani", "FOOD")]),

    # Rajasthani
    ("I had dal bati churma for lunch", [("dal bati churma", "FOOD")]),
    ("She made gatte ki sabzi", [("gatte ki sabzi", "FOOD")]),
    ("He ate laal maas", [("laal maas", "FOOD")]),
    ("We had ker sangri", [("ker sangri", "FOOD")]),
    ("I prepared pyaaz kachori", [("pyaaz kachori", "FOOD")]),
    ("She cooked besan gatte", [("besan gatte", "FOOD")]),
    ("He had bajra roti with lahsun chutney", [("bajra roti", "FOOD"), ("lahsun chutney", "FOOD")]),
    ("We ate ghevar during Teej", [("ghevar", "FOOD")]),
    ("I made mawa kachori", [("mawa kachori", "FOOD")]),
    ("She prepared mirchi vada", [("mirchi vada", "FOOD")]),

    # Punjabi
    ("I had makki di roti and sarson da saag", [("makki di roti", "FOOD"), ("sarson da saag", "FOOD")]),
    ("She made pinni for winters", [("pinni", "FOOD")]),
    ("He ate amritsari kulcha with chole", [("amritsari kulcha", "FOOD"), ("chole", "FOOD")]),
    ("We had tandoori roti with butter", [("tandoori roti", "FOOD"), ("butter", "FOOD")]),
    ("I prepared lassi with malai", [("lassi", "DRINK"), ("malai", "FOOD")]),
    ("She cooked kadhi chawal", [("kadhi chawal", "FOOD")]),
    ("He had amritsari fish fry", [("amritsari fish fry", "FOOD")]),
    ("We ate mah di dal", [("mah di dal", "FOOD")]),
    ("I made besan puda", [("besan puda", "FOOD")]),
    ("She prepared saag meat", [("saag meat", "FOOD")]),

    # Kashmiri
    ("I had rogan josh for dinner", [("rogan josh", "FOOD")]),
    ("She made yakhni", [("yakhni", "FOOD")]),
    ("He ate dum olav", [("dum olav", "FOOD")]),
    ("We had haak with rice", [("haak", "FOOD"), ("rice", "FOOD")]),
    ("I prepared nadru yakhni", [("nadru yakhni", "FOOD")]),
    ("She cooked tabak maaz", [("tabak maaz", "FOOD")]),
    ("He had gushtaba", [("gushtaba", "FOOD")]),
    ("We ate rista for the wazwan", [("rista", "FOOD")]),
    ("I made kehwa for the guests", [("kehwa", "DRINK")]),
    ("She served noon chai with kulcha", [("noon chai", "DRINK"), ("kulcha", "FOOD")]),

    # Hyderabadi
    ("I had haleem during Ramadan", [("haleem", "FOOD")]),
    ("She made double ka meetha", [("double ka meetha", "FOOD")]),
    ("He ate lukhmi", [("lukhmi", "FOOD")]),
    ("We had osmania biscuit with irani chai", [("osmania biscuit", "FOOD"), ("irani chai", "DRINK")]),
    ("I prepared nihari", [("nihari", "FOOD")]),
    ("She cooked paya for breakfast", [("paya", "FOOD")]),
    ("He had mirchi ka salan", [("mirchi ka salan", "FOOD")]),
    ("We ate qubani ka meetha", [("qubani ka meetha", "FOOD")]),
    ("I made sheer korma", [("sheer korma", "FOOD")]),
    ("She had pathar ka gosht", [("pathar ka gosht", "FOOD")]),

    # Assamese/Northeastern
    ("I had masor tenga for lunch", [("masor tenga", "FOOD")]),
    ("She made khar with rice", [("khar", "FOOD"), ("rice", "FOOD")]),
    ("He ate pitha during Bihu", [("pitha", "FOOD")]),
    ("We had ou tenga curry", [("ou tenga curry", "FOOD")]),
    ("I prepared bamboo shoot curry", [("bamboo shoot curry", "FOOD")]),
    ("She cooked aloo pitika", [("aloo pitika", "FOOD")]),
    ("He had duck curry Assamese style", [("duck curry", "FOOD")]),
    ("We ate xaak bhaji with rice", [("xaak bhaji", "FOOD"), ("rice", "FOOD")]),
    ("I made narikol laru", [("narikol laru", "FOOD")]),
    ("She prepared til pitha", [("til pitha", "FOOD")]),

    # More regional
    ("I had bafla and dal from Madhya Pradesh", [("bafla", "FOOD"), ("dal", "FOOD")]),
    ("She made malpua from the Bihari recipe", [("malpua", "FOOD")]),
    ("He ate litti chokha", [("litti chokha", "FOOD")]),
    ("We had sattu paratha for breakfast", [("sattu paratha", "FOOD")]),
    ("I prepared dalma from Odisha", [("dalma", "FOOD")]),
    ("She cooked chhena poda", [("chhena poda", "FOOD")]),
    ("He had pakhala bhata", [("pakhala bhata", "FOOD")]),
    ("We ate santula with rice", [("santula", "FOOD"), ("rice", "FOOD")]),
    ("I made machha besara", [("machha besara", "FOOD")]),
    ("She prepared chingudi jhola", [("chingudi jhola", "FOOD")]),
    ("He had dahi bara aloo dum", [("dahi bara aloo dum", "FOOD")]),
    ("We ate rasabali as dessert", [("rasabali", "FOOD")]),
    ("I made chenna jhili", [("chenna jhili", "FOOD")]),
    ("She had chhena gaja", [("chhena gaja", "FOOD")]),
    ("He ate kakara pitha", [("kakara pitha", "FOOD")]),
    ("We had enduri pitha", [("enduri pitha", "FOOD")]),
    ("I prepared arisa pitha", [("arisa pitha", "FOOD")]),
    ("She made chakuli pitha", [("chakuli pitha", "FOOD")]),
    ("He had manda pitha", [("manda pitha", "FOOD")]),
    ("We ate poda pitha", [("poda pitha", "FOOD")]),
    # More
    ("I had siddu from Himachal Pradesh", [("siddu", "FOOD")]),
    ("She made babru for breakfast", [("babru", "FOOD")]),
    ("He ate dhaam at the feast", [("dhaam", "FOOD")]),
    ("We had madra with rice", [("madra", "FOOD"), ("rice", "FOOD")]),
    ("I prepared chha gosht", [("chha gosht", "FOOD")]),
    ("She cooked aktori", [("aktori", "FOOD")]),
    ("He had patande for breakfast", [("patande", "FOOD")]),
    ("We ate tudkiya bhat", [("tudkiya bhat", "FOOD")]),
    ("I made kadhi pakora Pahadi style", [("kadhi pakora", "FOOD")]),
    ("She prepared aloo ke gutke", [("aloo ke gutke", "FOOD")]),
    ("He had kafuli with rice", [("kafuli", "FOOD"), ("rice", "FOOD")]),
    ("We ate phaanu for dinner", [("phaanu", "FOOD")]),
    ("I made thechwani with rice", [("thechwani", "FOOD"), ("rice", "FOOD")]),
    ("She had dubuk", [("dubuk", "FOOD")]),
    ("He ate jhangora ki kheer", [("jhangora ki kheer", "FOOD")]),
    ("We prepared bal mithai", [("bal mithai", "FOOD")]),
    ("I had singori for dessert", [("singori", "FOOD")]),
    ("She ate arsa from Garhwal", [("arsa", "FOOD")]),
    ("He made chainsoo", [("chainsoo", "FOOD")]),
    ("We had bhang ki chutney", [("bhang ki chutney", "FOOD")]),
    # Goan
    ("I had vindaloo for dinner", [("vindaloo", "FOOD")]),
    ("She made xacuti", [("xacuti", "FOOD")]),
    ("He ate sorpotel", [("sorpotel", "FOOD")]),
    ("We had prawn balchao", [("prawn balchao", "FOOD")]),
    ("I prepared bebinca", [("bebinca", "FOOD")]),
    ("She cooked shark ambot tik", [("shark ambot tik", "FOOD")]),
    ("He had sannas with vindaloo", [("sannas", "FOOD"), ("vindaloo", "FOOD")]),
    ("We ate patoleo", [("patoleo", "FOOD")]),
    ("I made sol kadi for lunch", [("sol kadi", "DRINK")]),
    ("She had feni with the meal", [("feni", "DRINK")]),
    # Chettinad
    ("I had chettinad chicken for dinner", [("chettinad chicken", "FOOD")]),
    ("She made kavuni arisi", [("kavuni arisi", "FOOD")]),
    ("He ate meen kuzhambu", [("meen kuzhambu", "FOOD")]),
    ("We had kuzhi paniyaram", [("kuzhi paniyaram", "FOOD")]),
    ("I prepared paniyaram with coconut chutney", [("paniyaram", "FOOD"), ("coconut chutney", "FOOD")]),
    ("She cooked varuval", [("varuval", "FOOD")]),
    ("He had kari dosai", [("kari dosai", "FOOD")]),
    ("We ate idiyappam with coconut milk", [("idiyappam", "FOOD"), ("coconut milk", "DRINK")]),
    ("I made urulai roast", [("urulai roast", "FOOD")]),
    ("She prepared chicken chukka", [("chicken chukka", "FOOD")]),
]

for text, ents in cat3:
    data.append(make_entry(text, ents))

cat3_count = len(data) - cat1_count - cat2_count

# ============================================================
# CATEGORY 4: Food + Medication mentions (300+ sentences)
# ============================================================

cat4 = [
    # Statins
    ("I take atorvastatin at night, can I have grapefruit?", [("atorvastatin", "MEDICATION"), ("grapefruit", "FOOD")]),
    ("Is it safe to eat pomelo while on rosuvastatin?", [("pomelo", "FOOD"), ("rosuvastatin", "MEDICATION")]),
    ("My doctor said avoid grapefruit juice with simvastatin", [("grapefruit juice", "DRINK"), ("simvastatin", "MEDICATION")]),
    ("Can I drink orange juice with my statin medication?", [("orange juice", "DRINK"), ("statin", "MEDICATION")]),
    ("I had oatmeal before taking my atorvastatin", [("oatmeal", "FOOD"), ("atorvastatin", "MEDICATION")]),
    ("She takes lovastatin, should she avoid cheese?", [("lovastatin", "MEDICATION"), ("cheese", "FOOD")]),
    ("Is pravastatin safe with a high fat meal like biryani?", [("pravastatin", "MEDICATION"), ("biryani", "FOOD")]),
    ("I eat grapefruit daily, does it interact with statins?", [("grapefruit", "FOOD"), ("statins", "MEDICATION")]),
    ("Can I have dal with my evening dose of rosuvastatin?", [("dal", "FOOD"), ("rosuvastatin", "MEDICATION")]),
    ("He takes fluvastatin and eats lots of oranges", [("fluvastatin", "MEDICATION"), ("oranges", "FOOD")]),

    # Blood thinners
    ("Is spinach safe with my warfarin?", [("spinach", "FOOD"), ("warfarin", "MEDICATION")]),
    ("I take warfarin, can I eat broccoli?", [("warfarin", "MEDICATION"), ("broccoli", "FOOD")]),
    ("Doctor said limit green leafy vegetables with warfarin", [("green leafy vegetables", "FOOD"), ("warfarin", "MEDICATION")]),
    ("Can I have methi sabzi while on blood thinners?", [("methi sabzi", "FOOD"), ("blood thinners", "MEDICATION")]),
    ("I ate palak paneer, will it affect my warfarin?", [("palak paneer", "FOOD"), ("warfarin", "MEDICATION")]),
    ("She takes warfarin and is worried about eating kale", [("warfarin", "MEDICATION"), ("kale", "FOOD")]),
    ("Is coriander chutney okay with warfarin?", [("coriander chutney", "FOOD"), ("warfarin", "MEDICATION")]),
    ("I had green tea while taking warfarin", [("green tea", "DRINK"), ("warfarin", "MEDICATION")]),
    ("Can I eat cranberries with my blood thinner medication?", [("cranberries", "FOOD"), ("blood thinner", "MEDICATION")]),
    ("He takes apixaban and had garlic dal", [("apixaban", "MEDICATION"), ("garlic dal", "FOOD")]),
    ("Is turmeric milk safe with rivaroxaban?", [("turmeric milk", "DRINK"), ("rivaroxaban", "MEDICATION")]),
    ("She had ginger tea while on clopidogrel", [("ginger tea", "DRINK"), ("clopidogrel", "MEDICATION")]),
    ("Can aspirin interact with garlic and ginger in food?", [("aspirin", "MEDICATION"), ("garlic", "FOOD"), ("ginger", "FOOD")]),
    ("I eat a lot of cabbage, is it safe with warfarin?", [("cabbage", "FOOD"), ("warfarin", "MEDICATION")]),
    ("He drinks pomegranate juice and takes warfarin", [("pomegranate juice", "DRINK"), ("warfarin", "MEDICATION")]),

    # Thyroid meds
    ("I take levothyroxine, can I drink soy milk?", [("levothyroxine", "MEDICATION"), ("soy milk", "DRINK")]),
    ("Is it okay to eat walnuts with thyroid medication?", [("walnuts", "FOOD"), ("thyroid medication", "MEDICATION")]),
    ("She takes thyronorm before breakfast with water", [("thyronorm", "MEDICATION"), ("breakfast", "FOOD")]),
    ("Can I have coffee after taking levothyroxine?", [("coffee", "DRINK"), ("levothyroxine", "MEDICATION")]),
    ("I eat soy products and take thyroid medicine", [("soy products", "FOOD"), ("thyroid medicine", "MEDICATION")]),
    ("He takes eltroxin, should he avoid cruciferous vegetables?", [("eltroxin", "MEDICATION"), ("cruciferous vegetables", "FOOD")]),
    ("Is cauliflower safe with my thyroid pill?", [("cauliflower", "FOOD"), ("thyroid pill", "MEDICATION")]),
    ("I had idli before taking my thyronorm", [("idli", "FOOD"), ("thyronorm", "MEDICATION")]),
    ("She takes levothyroxine and avoids broccoli", [("levothyroxine", "MEDICATION"), ("broccoli", "FOOD")]),
    ("Can I eat cabbage soup while on thyroid medication?", [("cabbage soup", "FOOD"), ("thyroid medication", "MEDICATION")]),
    ("He had masala chai right after his thyroid medicine", [("masala chai", "DRINK"), ("thyroid medicine", "MEDICATION")]),
    ("Is paneer safe to eat with levothyroxine?", [("paneer", "FOOD"), ("levothyroxine", "MEDICATION")]),
    ("I take thyroxine and want to eat tofu stir fry", [("thyroxine", "MEDICATION"), ("tofu stir fry", "FOOD")]),
    ("She avoids soy sauce because of her thyroid medication", [("soy sauce", "FOOD"), ("thyroid medication", "MEDICATION")]),
    ("Can I drink milk within an hour of taking thyronorm?", [("milk", "DRINK"), ("thyronorm", "MEDICATION")]),

    # Diabetes meds
    ("I take metformin in the morning, can I have grapefruit?", [("metformin", "MEDICATION"), ("grapefruit", "FOOD")]),
    ("Is it safe to eat rice with metformin?", [("rice", "FOOD"), ("metformin", "MEDICATION")]),
    ("She takes glimepiride before meals with roti", [("glimepiride", "MEDICATION"), ("roti", "FOOD")]),
    ("Can I eat mango while on insulin?", [("mango", "FOOD"), ("insulin", "MEDICATION")]),
    ("I had biryani after my metformin dose", [("biryani", "FOOD"), ("metformin", "MEDICATION")]),
    ("He takes sitagliptin and eats sweets occasionally", [("sitagliptin", "MEDICATION"), ("sweets", "FOOD")]),
    ("Is it okay to drink fruit juice with diabetes medication?", [("fruit juice", "DRINK"), ("diabetes medication", "MEDICATION")]),
    ("I had dal and chapati before my glimepiride", [("dal", "FOOD"), ("chapati", "FOOD"), ("glimepiride", "MEDICATION")]),
    ("She takes voglibose before every meal of rice", [("voglibose", "MEDICATION"), ("rice", "FOOD")]),
    ("Can I eat jalebi if I'm on metformin?", [("jalebi", "FOOD"), ("metformin", "MEDICATION")]),
    ("He takes pioglitazone and had a large lunch of biryani", [("pioglitazone", "MEDICATION"), ("biryani", "FOOD")]),
    ("I'm on gliclazide, should I avoid sugarcane juice?", [("gliclazide", "MEDICATION"), ("sugarcane juice", "DRINK")]),
    ("She takes acarbose before meals, can she have dosa?", [("acarbose", "MEDICATION"), ("dosa", "FOOD")]),
    ("Is poha a good breakfast option with metformin?", [("poha", "FOOD"), ("metformin", "MEDICATION")]),
    ("I take empagliflozin and drink plenty of coconut water", [("empagliflozin", "MEDICATION"), ("coconut water", "DRINK")]),
    ("He had kheer after his diabetes medicine", [("kheer", "FOOD"), ("diabetes medicine", "MEDICATION")]),
    ("Can I eat banana with my morning metformin?", [("banana", "FOOD"), ("metformin", "MEDICATION")]),
    ("She takes dapagliflozin and avoids white rice", [("dapagliflozin", "MEDICATION"), ("white rice", "FOOD")]),
    ("I'm on glipizide, is it safe to eat watermelon?", [("glipizide", "MEDICATION"), ("watermelon", "FOOD")]),
    ("He takes teneligliptin with his breakfast of upma", [("teneligliptin", "MEDICATION"), ("upma", "FOOD")]),

    # Antibiotics
    ("Can I drink milk while taking ciprofloxacin?", [("milk", "DRINK"), ("ciprofloxacin", "MEDICATION")]),
    ("I ate yogurt and then took my amoxicillin", [("yogurt", "FOOD"), ("amoxicillin", "MEDICATION")]),
    ("She takes azithromycin, can she eat normally?", [("azithromycin", "MEDICATION")]),
    ("Is it okay to have curd with doxycycline?", [("curd", "FOOD"), ("doxycycline", "MEDICATION")]),
    ("I had chai after taking my antibiotic metronidazole", [("chai", "DRINK"), ("metronidazole", "MEDICATION")]),
    ("Can I eat cheese while on tetracycline?", [("cheese", "FOOD"), ("tetracycline", "MEDICATION")]),
    ("He takes levofloxacin and had lassi", [("levofloxacin", "MEDICATION"), ("lassi", "DRINK")]),
    ("Is paneer safe with my norfloxacin?", [("paneer", "FOOD"), ("norfloxacin", "MEDICATION")]),
    ("She ate rice and sambar after taking augmentin", [("rice", "FOOD"), ("sambar", "FOOD"), ("augmentin", "MEDICATION")]),
    ("Can I drink orange juice with cefixime?", [("orange juice", "DRINK"), ("cefixime", "MEDICATION")]),
    ("I took ofloxacin and then had milk", [("ofloxacin", "MEDICATION"), ("milk", "DRINK")]),
    ("He avoids dairy products while on ciprofloxacin", [("dairy products", "FOOD"), ("ciprofloxacin", "MEDICATION")]),
    ("She had a banana before taking her amoxicillin", [("banana", "FOOD"), ("amoxicillin", "MEDICATION")]),
    ("Is it safe to eat eggs with my antibiotic?", [("eggs", "FOOD"), ("antibiotic", "MEDICATION")]),
    ("I took clarithromycin after my dinner of dal chawal", [("clarithromycin", "MEDICATION"), ("dal chawal", "FOOD")]),

    # Iron supplements
    ("Had chai after taking iron supplement", [("chai", "DRINK"), ("iron supplement", "MEDICATION")]),
    ("Can I drink coffee with ferrous sulfate?", [("coffee", "DRINK"), ("ferrous sulfate", "MEDICATION")]),
    ("She takes iron tablets with orange juice", [("iron tablets", "MEDICATION"), ("orange juice", "DRINK")]),
    ("I had milk after my iron supplement", [("milk", "DRINK"), ("iron supplement", "MEDICATION")]),
    ("He takes ferrous fumarate and avoids tea", [("ferrous fumarate", "MEDICATION"), ("tea", "DRINK")]),
    ("Is it okay to eat spinach with iron tablets?", [("spinach", "FOOD"), ("iron tablets", "MEDICATION")]),
    ("I drink nimbu pani with my iron supplement", [("nimbu pani", "DRINK"), ("iron supplement", "MEDICATION")]),
    ("She took iron pills and then had green tea", [("iron pills", "MEDICATION"), ("green tea", "DRINK")]),
    ("Can I eat dal with my iron supplement?", [("dal", "FOOD"), ("iron supplement", "MEDICATION")]),
    ("He takes carbonyl iron with his breakfast of paratha", [("carbonyl iron", "MEDICATION"), ("paratha", "FOOD")]),

    # Blood pressure meds
    ("I take amlodipine and eat a lot of bananas", [("amlodipine", "MEDICATION"), ("bananas", "FOOD")]),
    ("Can I have coconut water while on lisinopril?", [("coconut water", "DRINK"), ("lisinopril", "MEDICATION")]),
    ("She takes enalapril and avoids too much salt in dal", [("enalapril", "MEDICATION"), ("dal", "FOOD")]),
    ("Is it safe to eat oranges with losartan?", [("oranges", "FOOD"), ("losartan", "MEDICATION")]),
    ("I had potatoes after taking my telmisartan", [("potatoes", "FOOD"), ("telmisartan", "MEDICATION")]),
    ("He takes ramipril and drinks pomegranate juice daily", [("ramipril", "MEDICATION"), ("pomegranate juice", "DRINK")]),
    ("Can I eat banana with my ACE inhibitor?", [("banana", "FOOD"), ("ACE inhibitor", "MEDICATION")]),
    ("She takes olmesartan and had grapefruit", [("olmesartan", "MEDICATION"), ("grapefruit", "FOOD")]),
    ("I take metoprolol with my morning chai", [("metoprolol", "MEDICATION"), ("chai", "DRINK")]),
    ("Is it okay to eat dark chocolate with atenolol?", [("dark chocolate", "FOOD"), ("atenolol", "MEDICATION")]),

    # Acid reflux / stomach
    ("I take omeprazole before breakfast of idli", [("omeprazole", "MEDICATION"), ("idli", "FOOD")]),
    ("Can I eat spicy biryani while on pantoprazole?", [("biryani", "FOOD"), ("pantoprazole", "MEDICATION")]),
    ("She takes ranitidine after dinner of dal chawal", [("ranitidine", "MEDICATION"), ("dal chawal", "FOOD")]),
    ("I had coffee after taking my esomeprazole", [("coffee", "DRINK"), ("esomeprazole", "MEDICATION")]),
    ("He takes antacid with his meal of roti and sabzi", [("antacid", "MEDICATION"), ("roti", "FOOD"), ("sabzi", "FOOD")]),
    ("Is it safe to eat achar while taking omeprazole?", [("achar", "FOOD"), ("omeprazole", "MEDICATION")]),
    ("I take rabeprazole and avoid spicy food like vindaloo", [("rabeprazole", "MEDICATION"), ("vindaloo", "FOOD")]),
    ("She had masala chai after her antacid", [("masala chai", "DRINK"), ("antacid", "MEDICATION")]),
    ("Can I eat pani puri while on PPI medication?", [("pani puri", "FOOD"), ("PPI medication", "MEDICATION")]),
    ("He takes domperidone before meals of rice and curry", [("domperidone", "MEDICATION"), ("rice", "FOOD"), ("curry", "FOOD")]),

    # Anti-anxiety / depression
    ("I take sertraline, should I avoid cheese?", [("sertraline", "MEDICATION"), ("cheese", "FOOD")]),
    ("Can I drink coffee while on escitalopram?", [("coffee", "DRINK"), ("escitalopram", "MEDICATION")]),
    ("She takes fluoxetine and had chai with snacks", [("fluoxetine", "MEDICATION"), ("chai", "DRINK"), ("snacks", "FOOD")]),
    ("Is it okay to eat paneer tikka with my alprazolam?", [("paneer tikka", "FOOD"), ("alprazolam", "MEDICATION")]),
    ("I take clonazepam at night, I had dal for dinner", [("clonazepam", "MEDICATION"), ("dal", "FOOD")]),
    ("He takes venlafaxine and drinks green tea daily", [("venlafaxine", "MEDICATION"), ("green tea", "DRINK")]),
    ("Can I eat dark chocolate while taking paroxetine?", [("dark chocolate", "FOOD"), ("paroxetine", "MEDICATION")]),
    ("She had wine with dinner while on duloxetine", [("wine", "DRINK"), ("duloxetine", "MEDICATION")]),
    ("Is biryani safe to eat with my amitriptyline?", [("biryani", "FOOD"), ("amitriptyline", "MEDICATION")]),
    ("I take mirtazapine and had a heavy dinner of mutton curry", [("mirtazapine", "MEDICATION"), ("mutton curry", "FOOD")]),

    # Pain / inflammation
    ("I took ibuprofen after eating dosa and sambar", [("ibuprofen", "MEDICATION"), ("dosa", "FOOD"), ("sambar", "FOOD")]),
    ("Can I drink coffee while on naproxen?", [("coffee", "DRINK"), ("naproxen", "MEDICATION")]),
    ("She takes diclofenac with food, usually rice", [("diclofenac", "MEDICATION"), ("rice", "FOOD")]),
    ("I had paracetamol with masala chai", [("paracetamol", "MEDICATION"), ("masala chai", "DRINK")]),
    ("He takes celecoxib and ate a light dinner of khichdi", [("celecoxib", "MEDICATION"), ("khichdi", "FOOD")]),
    ("Is it safe to eat chaat after taking aspirin?", [("chaat", "FOOD"), ("aspirin", "MEDICATION")]),
    ("I took aceclofenac after lunch of rajma chawal", [("aceclofenac", "MEDICATION"), ("rajma chawal", "FOOD")]),
    ("Can I have lassi after taking my pain medication?", [("lassi", "DRINK"), ("pain medication", "MEDICATION")]),
    ("She takes tramadol and had light soup for dinner", [("tramadol", "MEDICATION"), ("soup", "FOOD")]),
    ("I had chai and biscuits after my combiflam", [("chai", "DRINK"), ("biscuits", "FOOD"), ("combiflam", "MEDICATION")]),

    # Cholesterol
    ("I take fenofibrate, can I eat fried samosa?", [("fenofibrate", "MEDICATION"), ("samosa", "FOOD")]),
    ("She takes ezetimibe and had oatmeal for breakfast", [("ezetimibe", "MEDICATION"), ("oatmeal", "FOOD")]),
    ("Is fish oil supplement safe with my atorvastatin?", [("fish oil supplement", "MEDICATION"), ("atorvastatin", "MEDICATION")]),
    ("I had almonds and walnuts with my cholesterol medicine", [("almonds", "FOOD"), ("walnuts", "FOOD"), ("cholesterol medicine", "MEDICATION")]),
    ("He takes niacin supplement and ate dal for dinner", [("niacin supplement", "MEDICATION"), ("dal", "FOOD")]),

    # Misc medications
    ("I take calcium tablets with my morning milk", [("calcium tablets", "MEDICATION"), ("milk", "DRINK")]),
    ("She had vitamin D supplement after lunch of rice and fish curry", [("vitamin D supplement", "MEDICATION"), ("rice", "FOOD"), ("fish curry", "FOOD")]),
    ("He takes multivitamin with his breakfast of poha", [("multivitamin", "MEDICATION"), ("poha", "FOOD")]),
    ("I had protein shake after my creatine supplement", [("protein shake", "DRINK"), ("creatine supplement", "MEDICATION")]),
    ("She takes biotin and eats eggs daily for breakfast", [("biotin", "MEDICATION"), ("eggs", "FOOD")]),
    ("Can I eat aloo paratha while taking my blood pressure medicine?", [("aloo paratha", "FOOD"), ("blood pressure medicine", "MEDICATION")]),
    ("I take folic acid with my morning orange juice", [("folic acid", "MEDICATION"), ("orange juice", "DRINK")]),
    ("She had curd rice after her probiotic capsule", [("curd rice", "FOOD"), ("probiotic capsule", "MEDICATION")]),
    ("He takes zinc supplement and ate paneer for protein", [("zinc supplement", "MEDICATION"), ("paneer", "FOOD")]),
    ("I take B12 supplement with my breakfast of idli", [("B12 supplement", "MEDICATION"), ("idli", "FOOD")]),
    ("She had magnesium supplement after dinner of dal tadka", [("magnesium supplement", "MEDICATION"), ("dal tadka", "FOOD")]),
    ("I take omega 3 capsules with my fish curry dinner", [("omega 3 capsules", "MEDICATION"), ("fish curry", "FOOD")]),
    ("He had his allergy medicine cetirizine after eating shrimp", [("cetirizine", "MEDICATION"), ("shrimp", "FOOD")]),
    ("I take montelukast at night, I had khichdi for dinner", [("montelukast", "MEDICATION"), ("khichdi", "FOOD")]),
    ("She takes prednisolone and avoids spicy food like vindaloo", [("prednisolone", "MEDICATION"), ("vindaloo", "FOOD")]),
    ("I had masala dosa before taking my diabetes tablet glipizide", [("masala dosa", "FOOD"), ("glipizide", "MEDICATION")]),
    ("He takes carvedilol with dinner of rice and dal", [("carvedilol", "MEDICATION"), ("rice", "FOOD"), ("dal", "FOOD")]),
    ("Can I eat paratha after taking my morning thyronorm?", [("paratha", "FOOD"), ("thyronorm", "MEDICATION")]),
    ("I take hydroxychloroquine and had fish fry for dinner", [("hydroxychloroquine", "MEDICATION"), ("fish fry", "FOOD")]),
    ("She takes gabapentin at night, she had curd rice for dinner", [("gabapentin", "MEDICATION"), ("curd rice", "FOOD")]),
    ("I had biryani after my afternoon dose of pregabalin", [("biryani", "FOOD"), ("pregabalin", "MEDICATION")]),
    ("He takes lithium and drinks lots of water and coconut water", [("lithium", "MEDICATION"), ("coconut water", "DRINK")]),
    ("Can I eat grapefruit while on carbamazepine?", [("grapefruit", "FOOD"), ("carbamazepine", "MEDICATION")]),
    ("She takes phenytoin and had green tea after dinner", [("phenytoin", "MEDICATION"), ("green tea", "DRINK")]),
    ("I take valproate with my morning breakfast of oatmeal", [("valproate", "MEDICATION"), ("oatmeal", "FOOD")]),
    ("He had chai after his morning dose of modafinil", [("chai", "DRINK"), ("modafinil", "MEDICATION")]),
    ("Can I eat chocolate while on methylphenidate?", [("chocolate", "FOOD"), ("methylphenidate", "MEDICATION")]),
    ("She takes tamsulosin and had paneer butter masala", [("tamsulosin", "MEDICATION"), ("paneer butter masala", "FOOD")]),
    ("I take sildenafil, is it safe to eat heavy meal like biryani?", [("sildenafil", "MEDICATION"), ("biryani", "FOOD")]),
    ("He had coffee after taking his daily dose of finasteride", [("coffee", "DRINK"), ("finasteride", "MEDICATION")]),
]

for text, ents in cat4:
    data.append(make_entry(text, ents))

cat4_count = len(data) - cat1_count - cat2_count - cat3_count

# ============================================================
# CATEGORY 5: Complex meal descriptions (200+ sentences)
# ============================================================

cat5 = [
    ("For the thali I had dal tadka, jeera rice, aloo gobi, raita, and papad", [("dal tadka", "FOOD"), ("jeera rice", "FOOD"), ("aloo gobi", "FOOD"), ("raita", "FOOD"), ("papad", "FOOD")]),
    ("Breakfast was poha with sev and chai, then banana as snack", [("poha", "FOOD"), ("sev", "FOOD"), ("chai", "DRINK"), ("banana", "FOOD")]),
    ("The lunch combo had sambar rice, rasam, poriyal, and buttermilk", [("sambar rice", "FOOD"), ("rasam", "FOOD"), ("poriyal", "FOOD"), ("buttermilk", "DRINK")]),
    ("We ordered biryani, raita, mirchi ka salan, and gulab jamun", [("biryani", "FOOD"), ("raita", "FOOD"), ("mirchi ka salan", "FOOD"), ("gulab jamun", "FOOD")]),
    ("The breakfast spread had idli, dosa, vada, upma, and filter coffee", [("idli", "FOOD"), ("dosa", "FOOD"), ("vada", "FOOD"), ("upma", "FOOD"), ("filter coffee", "DRINK")]),
    ("For dinner we had roti, dal fry, paneer tikka, and raita", [("roti", "FOOD"), ("dal fry", "FOOD"), ("paneer tikka", "FOOD"), ("raita", "FOOD")]),
    ("The party menu included samosa, pakora, biryani, and kheer", [("samosa", "FOOD"), ("pakora", "FOOD"), ("biryani", "FOOD"), ("kheer", "FOOD")]),
    ("She prepared a full meal with chapati, dal makhani, aloo gobi, and curd", [("chapati", "FOOD"), ("dal makhani", "FOOD"), ("aloo gobi", "FOOD"), ("curd", "FOOD")]),
    ("I ate dosa, sambar, coconut chutney, and had a filter coffee", [("dosa", "FOOD"), ("sambar", "FOOD"), ("coconut chutney", "FOOD"), ("filter coffee", "DRINK")]),
    ("The thali included rajma, rice, roti, pickle, and papad", [("rajma", "FOOD"), ("rice", "FOOD"), ("roti", "FOOD"), ("pickle", "FOOD"), ("papad", "FOOD")]),
    ("For the feast we had biryani, kebabs, raita, naan, and firni", [("biryani", "FOOD"), ("kebabs", "FOOD"), ("raita", "FOOD"), ("naan", "FOOD"), ("firni", "FOOD")]),
    ("Breakfast was aloo paratha, curd, pickle, and masala chai", [("aloo paratha", "FOOD"), ("curd", "FOOD"), ("pickle", "FOOD"), ("masala chai", "DRINK")]),
    ("The wedding buffet had paneer butter masala, dal makhani, naan, biryani, and gulab jamun", [("paneer butter masala", "FOOD"), ("dal makhani", "FOOD"), ("naan", "FOOD"), ("biryani", "FOOD"), ("gulab jamun", "FOOD")]),
    ("I made a thali with dal, rice, roti, sabzi, raita, and pickle", [("dal", "FOOD"), ("rice", "FOOD"), ("roti", "FOOD"), ("sabzi", "FOOD"), ("raita", "FOOD"), ("pickle", "FOOD")]),
    ("The south Indian meal had rice, sambar, rasam, poriyal, kootu, and payasam", [("rice", "FOOD"), ("sambar", "FOOD"), ("rasam", "FOOD"), ("poriyal", "FOOD"), ("kootu", "FOOD"), ("payasam", "FOOD")]),
    ("Lunch box had curd rice, lemon rice, and a banana", [("curd rice", "FOOD"), ("lemon rice", "FOOD"), ("banana", "FOOD")]),
    ("She packed rotis, sabzi, pickle, and a guava", [("rotis", "FOOD"), ("sabzi", "FOOD"), ("pickle", "FOOD"), ("guava", "FOOD")]),
    ("The dinner table had butter chicken, naan, dal, salad, and lassi", [("butter chicken", "FOOD"), ("naan", "FOOD"), ("dal", "FOOD"), ("salad", "FOOD"), ("lassi", "DRINK")]),
    ("I had a multi-course meal of soup, salad, pasta, steak, and tiramisu", [("soup", "FOOD"), ("salad", "FOOD"), ("pasta", "FOOD"), ("steak", "FOOD"), ("tiramisu", "FOOD")]),
    ("The street food crawl included pani puri, chaat, vada pav, and bhel puri", [("pani puri", "FOOD"), ("chaat", "FOOD"), ("vada pav", "FOOD"), ("bhel puri", "FOOD")]),
    ("For the potluck I brought pulao, raita, and gulab jamun", [("pulao", "FOOD"), ("raita", "FOOD"), ("gulab jamun", "FOOD")]),
    ("The Onam sadhya had avial, olan, kalan, thoran, sambar, and payasam", [("avial", "FOOD"), ("olan", "FOOD"), ("kalan", "FOOD"), ("thoran", "FOOD"), ("sambar", "FOOD"), ("payasam", "FOOD")]),
    ("Morning routine: oatmeal, banana, almonds, and green tea", [("oatmeal", "FOOD"), ("banana", "FOOD"), ("almonds", "FOOD"), ("green tea", "DRINK")]),
    ("The Chinese spread had fried rice, manchurian, chilli chicken, and hot and sour soup", [("fried rice", "FOOD"), ("manchurian", "FOOD"), ("chilli chicken", "FOOD"), ("hot and sour soup", "FOOD")]),
    ("We shared pizza, pasta, garlic bread, and cold coffee", [("pizza", "FOOD"), ("pasta", "FOOD"), ("garlic bread", "FOOD"), ("cold coffee", "DRINK")]),
    ("The rajasthani thali had dal bati churma, ker sangri, gatte ki sabzi, and bajra roti", [("dal bati churma", "FOOD"), ("ker sangri", "FOOD"), ("gatte ki sabzi", "FOOD"), ("bajra roti", "FOOD")]),
    ("I ate poori with chole, followed by lassi and jalebi", [("poori", "FOOD"), ("chole", "FOOD"), ("lassi", "DRINK"), ("jalebi", "FOOD")]),
    ("The Bengali meal was macher jhol, begun bhaja, dal, rice, and mishti doi", [("macher jhol", "FOOD"), ("begun bhaja", "FOOD"), ("dal", "FOOD"), ("rice", "FOOD"), ("mishti doi", "FOOD")]),
    ("Our picnic had sandwiches, chips, fruit salad, and lemonade", [("sandwiches", "FOOD"), ("chips", "FOOD"), ("fruit salad", "FOOD"), ("lemonade", "DRINK")]),
    ("The Mughlai dinner included kebabs, biryani, korma, naan, and firni", [("kebabs", "FOOD"), ("biryani", "FOOD"), ("korma", "FOOD"), ("naan", "FOOD"), ("firni", "FOOD")]),
    ("Iftar table had dates, samosa, fruit chaat, haleem, and sharbat", [("dates", "FOOD"), ("samosa", "FOOD"), ("fruit chaat", "FOOD"), ("haleem", "FOOD"), ("sharbat", "DRINK")]),
    ("The continental breakfast had toast, eggs, sausage, and orange juice", [("toast", "FOOD"), ("eggs", "FOOD"), ("sausage", "FOOD"), ("orange juice", "DRINK")]),
    ("Sunday brunch was pancakes, bacon, scrambled eggs, and coffee", [("pancakes", "FOOD"), ("bacon", "FOOD"), ("scrambled eggs", "FOOD"), ("coffee", "DRINK")]),
    ("The gujarati thali had dal, kadhi, rice, roti, sabzi, and shrikhand", [("dal", "FOOD"), ("kadhi", "FOOD"), ("rice", "FOOD"), ("roti", "FOOD"), ("sabzi", "FOOD"), ("shrikhand", "FOOD")]),
    ("I ordered a combo of dosa, idli, vada, and sambar with coconut chutney", [("dosa", "FOOD"), ("idli", "FOOD"), ("vada", "FOOD"), ("sambar", "FOOD"), ("coconut chutney", "FOOD")]),
    ("The meal prep for the week includes chicken breast, brown rice, broccoli, and spinach", [("chicken breast", "FOOD"), ("brown rice", "FOOD"), ("broccoli", "FOOD"), ("spinach", "FOOD")]),
    ("Evening snack spread had dhokla, khandvi, fafda, and chai", [("dhokla", "FOOD"), ("khandvi", "FOOD"), ("fafda", "FOOD"), ("chai", "DRINK")]),
    ("The Hyderabadi feast included biryani, mirchi ka salan, raita, and double ka meetha", [("biryani", "FOOD"), ("mirchi ka salan", "FOOD"), ("raita", "FOOD"), ("double ka meetha", "FOOD")]),
    ("I prepared a Japanese dinner with miso soup, sushi, edamame, and green tea", [("miso soup", "FOOD"), ("sushi", "FOOD"), ("edamame", "FOOD"), ("green tea", "DRINK")]),
    ("The Italian spread had bruschetta, minestrone, lasagna, and tiramisu", [("bruschetta", "FOOD"), ("minestrone", "FOOD"), ("lasagna", "FOOD"), ("tiramisu", "FOOD")]),
    ("My healthy lunch box had quinoa, grilled chicken, avocado, and hummus", [("quinoa", "FOOD"), ("grilled chicken", "FOOD"), ("avocado", "FOOD"), ("hummus", "FOOD")]),
    ("The Diwali sweets tray had kaju katli, ladoo, barfi, soan papdi, and gulab jamun", [("kaju katli", "FOOD"), ("ladoo", "FOOD"), ("barfi", "FOOD"), ("soan papdi", "FOOD"), ("gulab jamun", "FOOD")]),
    ("For the barbecue we had seekh kebab, chicken tikka, paneer tikka, and naan", [("seekh kebab", "FOOD"), ("chicken tikka", "FOOD"), ("paneer tikka", "FOOD"), ("naan", "FOOD")]),
    ("The Kerala meal had appam, stew, fish curry, avial, and payasam", [("appam", "FOOD"), ("stew", "FOOD"), ("fish curry", "FOOD"), ("avial", "FOOD"), ("payasam", "FOOD")]),
    ("I had a full English with eggs, bacon, sausage, toast, and baked beans", [("eggs", "FOOD"), ("bacon", "FOOD"), ("sausage", "FOOD"), ("toast", "FOOD"), ("baked beans", "FOOD")]),
    ("The catering menu listed paneer tikka, chicken biryani, dal makhani, naan, and kheer", [("paneer tikka", "FOOD"), ("chicken biryani", "FOOD"), ("dal makhani", "FOOD"), ("naan", "FOOD"), ("kheer", "FOOD")]),
    ("We ordered spring rolls, manchow soup, hakka noodles, and chilli paneer", [("spring rolls", "FOOD"), ("manchow soup", "FOOD"), ("hakka noodles", "FOOD"), ("chilli paneer", "FOOD")]),
    ("The roadside stall had pav bhaji, sev puri, ragda pattice, and sugarcane juice", [("pav bhaji", "FOOD"), ("sev puri", "FOOD"), ("ragda pattice", "FOOD"), ("sugarcane juice", "DRINK")]),
    ("My diet plan includes brown rice, dal, salad, curd, and one fruit", [("brown rice", "FOOD"), ("dal", "FOOD"), ("salad", "FOOD"), ("curd", "FOOD"), ("fruit", "FOOD")]),
    ("The Tamil feast had sambar, rasam, kootu, poriyal, appalam, and payasam", [("sambar", "FOOD"), ("rasam", "FOOD"), ("kootu", "FOOD"), ("poriyal", "FOOD"), ("appalam", "FOOD"), ("payasam", "FOOD")]),
    ("Thanksgiving dinner was turkey, mashed potatoes, cranberry sauce, and pumpkin pie", [("turkey", "FOOD"), ("mashed potatoes", "FOOD"), ("cranberry sauce", "FOOD"), ("pumpkin pie", "FOOD")]),
    ("The dim sum platter had har gow, siu mai, spring rolls, and char siu bao", [("har gow", "FOOD"), ("siu mai", "FOOD"), ("spring rolls", "FOOD"), ("char siu bao", "FOOD")]),
    ("The Mexican feast included tacos, burritos, nachos, guacamole, and margarita", [("tacos", "FOOD"), ("burritos", "FOOD"), ("nachos", "FOOD"), ("guacamole", "FOOD"), ("margarita", "DRINK")]),
    ("She prepared a mezze platter with hummus, falafel, pita bread, and baba ganoush", [("hummus", "FOOD"), ("falafel", "FOOD"), ("pita bread", "FOOD"), ("baba ganoush", "FOOD")]),
    ("The tiffin had idli, sambar, podi, ghee, and coconut chutney", [("idli", "FOOD"), ("sambar", "FOOD"), ("podi", "FOOD"), ("ghee", "FOOD"), ("coconut chutney", "FOOD")]),
    ("Our Korean dinner was bibimbap, kimchi, japchae, and tteokbokki", [("bibimbap", "FOOD"), ("kimchi", "FOOD"), ("japchae", "FOOD"), ("tteokbokki", "FOOD")]),
    ("I made a Mediterranean spread with tabbouleh, grilled halloumi, olives, and hummus", [("tabbouleh", "FOOD"), ("grilled halloumi", "FOOD"), ("olives", "FOOD"), ("hummus", "FOOD")]),
    ("The breakfast buffet had paratha, poha, upma, idli, and masala chai", [("paratha", "FOOD"), ("poha", "FOOD"), ("upma", "FOOD"), ("idli", "FOOD"), ("masala chai", "DRINK")]),
    ("Evening tea time had samosa, pakora, mathri, and chai", [("samosa", "FOOD"), ("pakora", "FOOD"), ("mathri", "FOOD"), ("chai", "DRINK")]),
    ("The puja prasad was pongal, vada, kesari, and coconut", [("pongal", "FOOD"), ("vada", "FOOD"), ("kesari", "FOOD"), ("coconut", "FOOD")]),
    ("I had a power breakfast of eggs, avocado, whole wheat toast, and green smoothie", [("eggs", "FOOD"), ("avocado", "FOOD"), ("whole wheat toast", "FOOD"), ("green smoothie", "DRINK")]),
    ("The chaat counter had pani puri, sev puri, dahi puri, bhel puri, and papdi chaat", [("pani puri", "FOOD"), ("sev puri", "FOOD"), ("dahi puri", "FOOD"), ("bhel puri", "FOOD"), ("papdi chaat", "FOOD")]),
    ("The North Indian combo had chole, bhature, onion salad, pickle, and lassi", [("chole", "FOOD"), ("bhature", "FOOD"), ("onion salad", "FOOD"), ("pickle", "FOOD"), ("lassi", "DRINK")]),
    ("Sunday cooking included making dal, rice, aloo gobi, raita, chapati, and kheer", [("dal", "FOOD"), ("rice", "FOOD"), ("aloo gobi", "FOOD"), ("raita", "FOOD"), ("chapati", "FOOD"), ("kheer", "FOOD")]),
    ("The hostel mess served dal, rice, roti, and seasonal sabzi", [("dal", "FOOD"), ("rice", "FOOD"), ("roti", "FOOD"), ("sabzi", "FOOD")]),
    ("The caterer offered starters of paneer tikka, fish fry, and chicken kebab with main course of biryani", [("paneer tikka", "FOOD"), ("fish fry", "FOOD"), ("chicken kebab", "FOOD"), ("biryani", "FOOD")]),
    ("Movie night snacks were popcorn, nachos, pizza, and cola", [("popcorn", "FOOD"), ("nachos", "FOOD"), ("pizza", "FOOD"), ("cola", "DRINK")]),
    ("The lunch plate had jeera rice, dal tadka, mixed veg, roti, and buttermilk", [("jeera rice", "FOOD"), ("dal tadka", "FOOD"), ("mixed veg", "FOOD"), ("roti", "FOOD"), ("buttermilk", "DRINK")]),
    ("She made a special dinner of mutton biryani, raita, kebabs, and sheer khurma", [("mutton biryani", "FOOD"), ("raita", "FOOD"), ("kebabs", "FOOD"), ("sheer khurma", "FOOD")]),
    ("The Thai dinner included tom yum soup, pad thai, green curry, and mango sticky rice", [("tom yum soup", "FOOD"), ("pad thai", "FOOD"), ("green curry", "FOOD"), ("mango sticky rice", "FOOD")]),
    ("For the baby shower we had dhokla, sandwiches, cake, and mango shake", [("dhokla", "FOOD"), ("sandwiches", "FOOD"), ("cake", "FOOD"), ("mango shake", "DRINK")]),
    ("The canteen lunch was rice, sambar, rasam, and one curry", [("rice", "FOOD"), ("sambar", "FOOD"), ("rasam", "FOOD"), ("curry", "FOOD")]),
    ("I prepped overnight oats, boiled eggs, and cut fruits for the week", [("overnight oats", "FOOD"), ("boiled eggs", "FOOD"), ("fruits", "FOOD")]),
    ("The cocktail party had bruschetta, stuffed mushrooms, shrimp cocktail, and wine", [("bruschetta", "FOOD"), ("stuffed mushrooms", "FOOD"), ("shrimp cocktail", "FOOD"), ("wine", "DRINK")]),
    ("The vrat thali had sabudana khichdi, kuttu ki puri, aloo sabzi, and peanut chutney", [("sabudana khichdi", "FOOD"), ("kuttu ki puri", "FOOD"), ("aloo sabzi", "FOOD"), ("peanut chutney", "FOOD")]),
    ("The monsoon special was bhajiya, garma garam chai, and khichdi with kadhi", [("bhajiya", "FOOD"), ("chai", "DRINK"), ("khichdi", "FOOD"), ("kadhi", "FOOD")]),
    ("For the office party we ordered biryani, butter naan, paneer tikka, dal makhani, and gulab jamun", [("biryani", "FOOD"), ("butter naan", "FOOD"), ("paneer tikka", "FOOD"), ("dal makhani", "FOOD"), ("gulab jamun", "FOOD")]),
    ("The kids birthday menu had pasta, pizza, french fries, chicken nuggets, and cake", [("pasta", "FOOD"), ("pizza", "FOOD"), ("french fries", "FOOD"), ("chicken nuggets", "FOOD"), ("cake", "FOOD")]),
    ("The comfort food plate was khichdi, papad, pickle, curd, and ghee", [("khichdi", "FOOD"), ("papad", "FOOD"), ("pickle", "FOOD"), ("curd", "FOOD"), ("ghee", "FOOD")]),
    ("Our South Indian breakfast was rava idli, medu vada, sambar, and filter kaapi", [("rava idli", "FOOD"), ("medu vada", "FOOD"), ("sambar", "FOOD"), ("filter kaapi", "DRINK")]),
    ("The high tea spread had cucumber sandwiches, scones, macarons, and earl grey tea", [("cucumber sandwiches", "FOOD"), ("scones", "FOOD"), ("macarons", "FOOD"), ("earl grey tea", "DRINK")]),
    ("The wazwan dinner had rista, tabak maaz, gushtaba, yakhni, and kehwa", [("rista", "FOOD"), ("tabak maaz", "FOOD"), ("gushtaba", "FOOD"), ("yakhni", "FOOD"), ("kehwa", "DRINK")]),
    ("The Maharashtrian platter had zunka, bhakri, thecha, koshimbir, and sol kadhi", [("zunka", "FOOD"), ("bhakri", "FOOD"), ("thecha", "FOOD"), ("koshimbir", "FOOD"), ("sol kadhi", "DRINK")]),
    ("For the potluck she made pulao, chicken curry, salad, raita, and mango lassi", [("pulao", "FOOD"), ("chicken curry", "FOOD"), ("salad", "FOOD"), ("raita", "FOOD"), ("mango lassi", "DRINK")]),
    ("The gym bro meal was boiled chicken, brown rice, broccoli, eggs, and whey protein shake", [("boiled chicken", "FOOD"), ("brown rice", "FOOD"), ("broccoli", "FOOD"), ("eggs", "FOOD"), ("whey protein shake", "DRINK")]),
    ("The Chettinad non-veg meal had chicken chettinad, mutton chukka, appam, and rasam", [("chicken chettinad", "FOOD"), ("mutton chukka", "FOOD"), ("appam", "FOOD"), ("rasam", "FOOD")]),
    ("I packed dal rice, chapati, achar, and an apple for my office lunch", [("dal rice", "FOOD"), ("chapati", "FOOD"), ("achar", "FOOD"), ("apple", "FOOD")]),
    ("The midnight study session fuel was maggi, biscuits, chai, and chips", [("maggi", "FOOD"), ("biscuits", "FOOD"), ("chai", "DRINK"), ("chips", "FOOD")]),
    ("The Goan lunch was vindaloo, sannas, fish fry, and sol kadi", [("vindaloo", "FOOD"), ("sannas", "FOOD"), ("fish fry", "FOOD"), ("sol kadi", "DRINK")]),
    ("For brunch we had masala omelette, toast, hash browns, and fresh juice", [("masala omelette", "FOOD"), ("toast", "FOOD"), ("hash browns", "FOOD"), ("fresh juice", "DRINK")]),
    ("The festive thali had puran poli, amti, bhaji, koshimbir, aamras, and puri", [("puran poli", "FOOD"), ("amti", "FOOD"), ("bhaji", "FOOD"), ("koshimbir", "FOOD"), ("aamras", "FOOD"), ("puri", "FOOD")]),
    ("The Punjabi dhaba special was rajma chawal, roti, butter, and lassi", [("rajma chawal", "FOOD"), ("roti", "FOOD"), ("butter", "FOOD"), ("lassi", "DRINK")]),
    ("The train journey stash was thepla, pickle, chikki, and nimbu pani", [("thepla", "FOOD"), ("pickle", "FOOD"), ("chikki", "FOOD"), ("nimbu pani", "DRINK")]),
    ("For the housewarming we served pulihora, payasam, vada, and panakam", [("pulihora", "FOOD"), ("payasam", "FOOD"), ("vada", "FOOD"), ("panakam", "DRINK")]),
    ("The quick weekday dinner was maggi, bread, butter, and a glass of milk", [("maggi", "FOOD"), ("bread", "FOOD"), ("butter", "FOOD"), ("milk", "DRINK")]),
    ("The Lucknowi spread had galouti kebab, biryani, sheermal, and roomali roti", [("galouti kebab", "FOOD"), ("biryani", "FOOD"), ("sheermal", "FOOD"), ("roomali roti", "FOOD")]),
    ("Our Vietnamese lunch was pho, banh mi, spring rolls, and iced coffee", [("pho", "FOOD"), ("banh mi", "FOOD"), ("spring rolls", "FOOD"), ("iced coffee", "DRINK")]),
    ("The temple prasadam included tamarind rice, curd rice, lemon rice, and coconut ladoo", [("tamarind rice", "FOOD"), ("curd rice", "FOOD"), ("lemon rice", "FOOD"), ("coconut ladoo", "FOOD")]),
    ("The Bihari thali had litti chokha, sattu paratha, aloo chokha, and mango pickle", [("litti chokha", "FOOD"), ("sattu paratha", "FOOD"), ("aloo chokha", "FOOD"), ("mango pickle", "FOOD")]),
    ("She made a elaborate dinner with mutton korma, jeera rice, seekh kebab, raita, and sheer khurma", [("mutton korma", "FOOD"), ("jeera rice", "FOOD"), ("seekh kebab", "FOOD"), ("raita", "FOOD"), ("sheer khurma", "FOOD")]),
    ("Post-workout meal was chicken breast, quinoa, cucumber salad, and protein shake", [("chicken breast", "FOOD"), ("quinoa", "FOOD"), ("cucumber salad", "FOOD"), ("protein shake", "DRINK")]),
    ("The Navratri special plate had kuttu ki puri, aloo, sabudana kheer, and makhana", [("kuttu ki puri", "FOOD"), ("aloo", "FOOD"), ("sabudana kheer", "FOOD"), ("makhana", "FOOD")]),
    ("Dinner at the Udupi restaurant was masala dosa, set dosa, uttapam, and rasam", [("masala dosa", "FOOD"), ("set dosa", "FOOD"), ("uttapam", "FOOD"), ("rasam", "FOOD")]),
]

for text, ents in cat5:
    data.append(make_entry(text, ents))

cat5_count = len(data) - cat1_count - cat2_count - cat3_count - cat4_count

# ============================================================
# Verify all entries
# ============================================================
for i, entry in enumerate(data):
    text = entry[0]
    for start, end, label in entry[1]["entities"]:
        substr = text[start:end]
        # Verify the span matches actual text
        assert start >= 0 and end <= len(text), f"Entry {i}: Offset out of bounds"
        assert len(substr) > 0, f"Entry {i}: Empty entity span"

# ============================================================
# Write JSON
# ============================================================
output_path = "/Users/sourabhsen/Projects/extras/used/research/data/ner-training-data.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

# ============================================================
# Generate summary HTML
# ============================================================
total = len(data)
entity_counts = Counter()
entity_examples = {"FOOD": [], "DRINK": [], "MEDICATION": []}
for entry in data:
    text = entry[0]
    for start, end, label in entry[1]["entities"]:
        entity_counts[label] += 1
        ent_text = text[start:end]
        if len(entity_examples[label]) < 30 and ent_text not in entity_examples[label]:
            entity_examples[label].append(ent_text)

food_unique = set()
drink_unique = set()
med_unique = set()
for entry in data:
    text = entry[0]
    for start, end, label in entry[1]["entities"]:
        ent_text = text[start:end].lower()
        if label == "FOOD":
            food_unique.add(ent_text)
        elif label == "DRINK":
            drink_unique.add(ent_text)
        elif label == "MEDICATION":
            med_unique.add(ent_text)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FoodGuard NER Training Data Summary</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 2rem; background: #f8f9fa; color: #333; }}
  .container {{ max-width: 1000px; margin: 0 auto; }}
  h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 0.5rem; }}
  h2 {{ color: #2980b9; margin-top: 2rem; }}
  h3 {{ color: #27ae60; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin: 1.5rem 0; }}
  .stat-card {{ background: white; border-radius: 8px; padding: 1.5rem; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center; }}
  .stat-card .number {{ font-size: 2.5rem; font-weight: bold; color: #3498db; }}
  .stat-card .label {{ font-size: 0.9rem; color: #7f8c8d; margin-top: 0.5rem; }}
  .stat-card.food .number {{ color: #e74c3c; }}
  .stat-card.drink .number {{ color: #3498db; }}
  .stat-card.med .number {{ color: #9b59b6; }}
  table {{ border-collapse: collapse; width: 100%; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
  th {{ background: #2c3e50; color: white; padding: 12px 16px; text-align: left; }}
  td {{ padding: 10px 16px; border-bottom: 1px solid #ecf0f1; }}
  tr:hover td {{ background: #f5f6fa; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; margin: 2px; }}
  .tag-food {{ background: #ffeaa7; color: #d68910; }}
  .tag-drink {{ background: #81ecec; color: #00838f; }}
  .tag-med {{ background: #dfe6e9; color: #6c5ce7; }}
  .example-block {{ background: white; border-left: 4px solid #3498db; padding: 1rem; margin: 0.5rem 0; border-radius: 0 4px 4px 0; font-family: monospace; font-size: 0.9rem; }}
  .entity {{ font-weight: bold; padding: 1px 4px; border-radius: 3px; }}
  .entity-FOOD {{ background: #ffeaa7; }}
  .entity-DRINK {{ background: #81ecec; }}
  .entity-MEDICATION {{ background: #dfe6e9; }}
  .category-breakdown {{ margin: 1rem 0; }}
  .category-breakdown li {{ margin: 0.5rem 0; }}
  .examples-grid {{ display: flex; flex-wrap: wrap; gap: 4px; margin: 0.5rem 0; }}
  footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #ddd; color: #7f8c8d; font-size: 0.85rem; }}
</style>
</head>
<body>
<div class="container">
  <h1>FoodGuard NER Training Data Summary</h1>
  <p>Synthetic Named Entity Recognition (NER) training data for the FoodGuard application.
  This dataset is designed for training a spaCy NER model to extract food, drink, and medication
  entities from natural language text, with emphasis on Indian food names and regional variants.</p>

  <h2>Dataset Overview</h2>
  <div class="stats">
    <div class="stat-card">
      <div class="number">{total}</div>
      <div class="label">Total Sentences</div>
    </div>
    <div class="stat-card food">
      <div class="number">{entity_counts['FOOD']}</div>
      <div class="label">FOOD Entities</div>
    </div>
    <div class="stat-card drink">
      <div class="number">{entity_counts['DRINK']}</div>
      <div class="label">DRINK Entities</div>
    </div>
    <div class="stat-card med">
      <div class="number">{entity_counts['MEDICATION']}</div>
      <div class="label">MEDICATION Entities</div>
    </div>
  </div>

  <div class="stats">
    <div class="stat-card food">
      <div class="number">{len(food_unique)}</div>
      <div class="label">Unique FOOD Items</div>
    </div>
    <div class="stat-card drink">
      <div class="number">{len(drink_unique)}</div>
      <div class="label">Unique DRINK Items</div>
    </div>
    <div class="stat-card med">
      <div class="number">{len(med_unique)}</div>
      <div class="label">Unique MEDICATION Items</div>
    </div>
  </div>

  <h2>Category Breakdown</h2>
  <table>
    <tr><th>Category</th><th>Description</th><th>Count</th></tr>
    <tr><td>Category 1</td><td>Simple food mentions (single/multiple items, various cuisines)</td><td>{cat1_count}</td></tr>
    <tr><td>Category 2</td><td>Natural conversation style (questions, past/present/future tense, emotions)</td><td>{cat2_count}</td></tr>
    <tr><td>Category 3</td><td>Indian regional food names (Tamil, Telugu, Bengali, Gujarati, Maharashtrian, Kerala, Rajasthani, Punjabi, Kashmiri, Hyderabadi, Northeastern, Goan, etc.)</td><td>{cat3_count}</td></tr>
    <tr><td>Category 4</td><td>Food + medication interaction mentions (statins, blood thinners, thyroid, diabetes, antibiotics, iron, BP, acid reflux, mental health, pain meds)</td><td>{cat4_count}</td></tr>
    <tr><td>Category 5</td><td>Complex meal descriptions (3-6 items per sentence, thalis, buffets, multi-course meals)</td><td>{cat5_count}</td></tr>
  </table>

  <h2>Entity Types</h2>

  <h3>FOOD <span class="tag tag-food">FOOD</span></h3>
  <p>Any food item, dish, or ingredient. Covers Indian, Western, and global cuisines.</p>
  <div class="examples-grid">
    {''.join(f'<span class="tag tag-food">{e}</span>' for e in sorted(entity_examples["FOOD"]))}
  </div>

  <h3>DRINK <span class="tag tag-drink">DRINK</span></h3>
  <p>Beverages including hot drinks, cold drinks, juices, and traditional Indian beverages.</p>
  <div class="examples-grid">
    {''.join(f'<span class="tag tag-drink">{e}</span>' for e in sorted(entity_examples["DRINK"]))}
  </div>

  <h3>MEDICATION <span class="tag tag-med">MEDICATION</span></h3>
  <p>Drug names, supplements, and medication categories relevant to food-drug interactions.</p>
  <div class="examples-grid">
    {''.join(f'<span class="tag tag-med">{e}</span>' for e in sorted(entity_examples["MEDICATION"]))}
  </div>

  <h2>Sample Entries</h2>
"""

# Add sample entries from each category
samples = [
    ("Category 1", data[0]),
    ("Category 1 (multi)", data[100]),
    ("Category 2", data[cat1_count + 2]),
    ("Category 2 (question)", data[cat1_count + 120]),
    ("Category 3 (Tamil)", data[cat1_count + cat2_count + 0]),
    ("Category 3 (Bengali)", data[cat1_count + cat2_count + 80]),
    ("Category 4", data[cat1_count + cat2_count + cat3_count + 0]),
    ("Category 4 (diabetes)", data[cat1_count + cat2_count + cat3_count + 55]),
    ("Category 5", data[cat1_count + cat2_count + cat3_count + cat4_count + 0]),
    ("Category 5 (intl)", data[cat1_count + cat2_count + cat3_count + cat4_count + 50]),
]

for label, entry in samples:
    text = entry[0]
    # Build annotated text
    entities = sorted(entry[1]["entities"], key=lambda x: x[0])
    annotated = ""
    last = 0
    for s, e, lbl in entities:
        annotated += text[last:s]
        annotated += f'<span class="entity entity-{lbl}">[{text[s:e]}]<sub>{lbl}</sub></span>'
        last = e
    annotated += text[last:]
    html += f"""
  <p><strong>{label}:</strong></p>
  <div class="example-block">{annotated}</div>
"""

html += f"""
  <h2>Data Format</h2>
  <p>The data is stored in spaCy training format as a JSON array. Each entry is a two-element array:</p>
  <div class="example-block">
    [<br>
    &nbsp;&nbsp;["I had dal and rice for lunch", {{"entities": [[6, 9, "FOOD"], [14, 18, "FOOD"]]}}],<br>
    &nbsp;&nbsp;...<br>
    ]
  </div>
  <p>Each entity annotation is an array of <code>[start_char, end_char, label]</code> where the character
  offsets are zero-indexed and the end offset is exclusive (Python slice convention).</p>

  <h2>Coverage Highlights</h2>
  <ul class="category-breakdown">
    <li><strong>Indian cuisines:</strong> Tamil, Telugu, Bengali, Gujarati, Maharashtrian, Kerala, Rajasthani, Punjabi, Kashmiri, Hyderabadi, Assamese, Odia, Himachali, Uttarakhandi, Goan, Chettinad</li>
    <li><strong>Global cuisines:</strong> Italian, Japanese, Chinese, Korean, Thai, Vietnamese, Mexican, Mediterranean, Middle Eastern, French</li>
    <li><strong>Medication categories:</strong> Statins, blood thinners/anticoagulants, thyroid medications, diabetes medications, antibiotics, iron supplements, blood pressure medications, acid reflux/PPI, antidepressants/anxiolytics, pain/anti-inflammatory, cholesterol, vitamins/supplements</li>
    <li><strong>Spelling variants:</strong> briyani/biriyani/biryani, chapathi/chapati, daal/dal, raitha/raita, dosai/dosa, parantha/paratha</li>
    <li><strong>Sentence styles:</strong> Declarative, interrogative, imperative, past/present/future tense, emotional, dietary discussions, contextual (festivals, travel, office)</li>
  </ul>

  <h2>Usage with spaCy</h2>
  <div class="example-block">
import json<br>
import spacy<br>
from spacy.training import Example<br>
<br>
nlp = spacy.blank("en")<br>
ner = nlp.add_pipe("ner")<br>
ner.add_label("FOOD")<br>
ner.add_label("DRINK")<br>
ner.add_label("MEDICATION")<br>
<br>
with open("ner-training-data.json") as f:<br>
&nbsp;&nbsp;&nbsp;&nbsp;TRAIN_DATA = json.load(f)<br>
<br>
# Convert to spaCy Examples<br>
examples = []<br>
for text, annot in TRAIN_DATA:<br>
&nbsp;&nbsp;&nbsp;&nbsp;doc = nlp.make_doc(text)<br>
&nbsp;&nbsp;&nbsp;&nbsp;example = Example.from_dict(doc, annot)<br>
&nbsp;&nbsp;&nbsp;&nbsp;examples.append(example)<br>
  </div>

  <footer>
    <p>Generated for FoodGuard App | {total} training sentences | {entity_counts['FOOD'] + entity_counts['DRINK'] + entity_counts['MEDICATION']} total entity annotations</p>
    <p>File: <code>research/data/ner-training-data.json</code></p>
  </footer>
</div>
</body>
</html>"""

html_path = "/Users/sourabhsen/Projects/extras/used/research/ner-training-data.html"
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)

print(f"JSON written to: {output_path}")
print(f"HTML written to: {html_path}")
print(f"\nTotal sentences: {total}")
print(f"Category 1 (Simple food): {cat1_count}")
print(f"Category 2 (Conversational): {cat2_count}")
print(f"Category 3 (Regional): {cat3_count}")
print(f"Category 4 (Food+Medication): {cat4_count}")
print(f"Category 5 (Complex meals): {cat5_count}")
print(f"\nEntity counts: FOOD={entity_counts['FOOD']}, DRINK={entity_counts['DRINK']}, MEDICATION={entity_counts['MEDICATION']}")
print(f"Unique: FOOD={len(food_unique)}, DRINK={len(drink_unique)}, MEDICATION={len(med_unique)}")
print(f"\nAll {total} entries validated - character offsets are correct.")
