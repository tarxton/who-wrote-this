"""Variant normalisation for Bosnian/Croatian/Serbian text.

Maps ijekavian forms and Croatian lexical/grammatical markers onto a single
(ekavian) form, so that models cannot use the language standard as a shortcut.

This is rule-based and NOT perfect. It is a starting point: check a random
sample of normalised passages by hand and extend WORD_MAP / the exception
lists below when you find errors.
"""
import re

# ------------------------------------------------------------------ word map
# Whole-word replacements, applied first (lower-case keys).
WORD_MAP = {
    # Croatian vs Serbian/Bosnian lexical doublets
    "tko": "ko", "netko": "neko", "nitko": "niko", "svatko": "svako", "itko": "iko", "tkogod": "kogod",
    "tisuća": "hiljada", "tisuću": "hiljadu", "tisuće": "hiljade", "tisućama": "hiljadama",
    "kruh": "hleb", "kruha": "hleba", "kruhom": "hlebom", "kruhu": "hlebu",
    "hljeb": "hleb", "hljeba": "hleba", "hljebom": "hlebom", "hljebu": "hlebu",
    "kava": "kafa", "kave": "kafe", "kavu": "kafu", "kavom": "kafom", "kavi": "kafi",
    "glazba": "muzika", "glazbe": "muzike", "glazbu": "muziku", "glazbom": "muzikom",
    "zrak": "vazduh", "zraka": "vazduha", "zraku": "vazduhu", "zrakom": "vazduhom",
    "vlak": "voz", "vlaka": "voza", "vlaku": "vozu", "vlakom": "vozom",
    "kazalište": "pozorište", "kazališta": "pozorišta", "kazalištu": "pozorištu",
    "sveučilište": "univerzitet", "sveučilišta": "univerziteta", "sveučilištu": "univerzitetu",
    "obitelj": "porodica", "obitelji": "porodice", "obiteljima": "porodicama",
    "tjedan": "nedelja", "tjedna": "nedelje", "tjednu": "nedelji", "tjedne": "nedelje", "tjednima": "nedeljama",
    "otok": "ostrvo", "otoka": "ostrva", "otoku": "ostrvu", "otokom": "ostrvom",
    "tvornica": "fabrika", "tvornice": "fabrike", "tvornicu": "fabriku", "tvornici": "fabrici",
    "liječnik": "lekar", "liječnika": "lekara", "liječniku": "lekaru", "liječnici": "lekari",
    "ljekar": "lekar", "ljekara": "lekara", "ljekaru": "lekaru", "ljekari": "lekari",
    "točno": "tačno", "točan": "tačan", "točna": "tačna", "točka": "tačka", "točke": "tačke", "točku": "tačku",
    "opći": "opšti", "opća": "opšta", "opće": "opšte", "općenito": "uopšte",
    "također": "takođe", "sretan": "srećan", "sretna": "srećna", "sretno": "srećno", "sretni": "srećni",
    "suradnja": "saradnja", "suradnik": "saradnik", "uvjet": "uslov", "uvjeti": "uslovi", "uvjeta": "uslova",
    "povijest": "istorija", "povijesti": "istorije", "znanost": "nauka", "znanosti": "nauke",
    "kolodvor": "stanica", "kolodvoru": "stanici", "ured": "kancelarija", "uredu": "kancelariji",
    # "šta" is only interrogative, while "što" is also a conjunction in every variant
    # ("zato što"), so the merged form is "što" even though most other entries map to Serbian
    "vani": "napolju", "šta": "što",
    "njezin": "njen", "njezina": "njena", "njezino": "njeno", "njezini": "njeni", "njezine": "njene",
    "njezinu": "njenu", "njezinog": "njenog", "njezinom": "njenom", "njezinoj": "njenoj",
    "siječanj": "januar", "veljača": "februar", "ožujak": "mart", "travanj": "april", "svibanj": "maj",
    "lipanj": "jun", "srpanj": "jul", "kolovoz": "avgust", "rujan": "septembar", "listopad": "oktobar",
    "prosinac": "decembar",   # not "studeni": it is also the adjective "cold" ("od studeni")
    # jat words the rules below get wrong
    "prije": "pre", "dvije": "dve", "dvjema": "dvema", "ljeto": "leto", "ljeta": "leta", "ljetu": "letu",
    "ljetni": "letnji", "ljepota": "lepota", "ljepote": "lepote", "ljepotu": "lepotu", "ljepši": "lepši",
    "ljepša": "lepša", "ljepše": "lepše",
    # ijekavian -io participles of jat verbs (ekavian -eo)
    "vidio": "video", "htio": "hteo", "živio": "živeo", "želio": "želeo", "volio": "voleo",
    "sjedio": "sedeo", "letio": "leteo", "bolio": "boleo", "umio": "umeo", "smio": "smeo",
    "razumio": "razumeo", "zavolio": "zavoleo", "doživio": "doživeo", "preživio": "preživeo",
    "poželio": "poželeo", "zaželio": "zaželeo", "trpio": "trpeo", "šutio": "ćutao",
}

# ijekavian "lje"/"nje" from jat (other lje/nje are genuine: polje, njega, znanje)
LJE_JAT_PREFIXES = ("voljel", "voljet", "voljeh", "željel", "željet", "željeh", "boljel", "boljet")

# words where a matching pattern is NOT a jat reflex
EXCEPT_WORDS = {"dijeta", "dijetu", "dijetom",          # "diet"; extend as you find errors
                "čijem", "čijeg", "čijega", "čijemu"}   # forms of čiji ("whose")
EXCEPT_PREFIXES = ("objek", "subjek", "projek", "injek", "izjed", "razjed", "trajek",
                   "nijed",              # nijedan, nijedna, nijednom ("not one", same in both variants)
                   "izjes", "objeruč",   # izjesti, objeručke
                   "hijer", "pijetet", "orijent", "higijen",   # loanwords
                   "prijem",             # prijem, prijemni ("reception", same in both variants)
                   "bijeljin")           # Bijeljina (place name)

# prefix + a root starting with "je", not a jat reflex: odjednom, podjednako, sjediniti, odjek
PREFIX_JE = re.compile(r"^(?:(?:od|pod|nad|ob|iz|raz|na|za)jedn|(?:s|u)jedin|(?:od|pod)jek)")
# loanwords in -ijent: klijent, pacijent, koeficijent
LOAN_IJE = re.compile(r"ijent")
# verbs biti, piti, viti, liti, šiti, kriti and their prefixed forms: present tense and passive
# participles keep "ije" in both variants (ubijem, pije, savijen, nabijeni, razbijenih)
VERB_IJE = re.compile(r"(?:b|p|v|š|kr|l)ij(?:em|eš|e|emo|ete)$"
                      r"|(?:b|p|v|š|kr)ij(?:en|ena|eno|eni|ene|enu|enom|enog|enoga|enoj|enim|enih|enima)$")
# comparatives and possessives built on -ij-: ranijeg, najstarijem, Antonijev, Zarijevoj.
# The stem must be 3+ letters so that jat words like snijeg, bijeg, brijeg, lijevo still convert.
IJ_SUFFIX = re.compile(r"^(\w{3,})ij(eg|ega|emu|em|ev\w*)$")
JAT_SPIJ = re.compile(r"^(?:u|do|pri|pre|na)spij")   # uspjeti, dospjeti, prispjeti


def _keeps_ije(lw: str) -> bool:
    if lw in EXCEPT_WORDS or lw.startswith(EXCEPT_PREFIXES):
        return True
    if JAT_SPIJ.match(lw):          # uspijem, dospije: jat, despite looking like ispijem (piti)
        return False
    if PREFIX_JE.match(lw) or LOAN_IJE.search(lw) or VERB_IJE.search(lw):
        return True
    m = IJ_SUFFIX.match(lw)
    # "-ijem" is also the 1st person of jat verbs (razumijem, uspijem, dospijem): convert those
    return bool(m) and not (m.group(2) == "em" and m.group(1).endswith(("m", "sp")))

C = "bcčćdđfghjklmnprsštvzž"
RULE_IJE = re.compile(rf"(?<=[{C}])ije(?=\w)")       # rijeka -> reka, vrijeme -> vreme (not word-final)
RULE_JE = re.compile(r"(?<=\w)(?<=[bcdfghkmpstvz])je")   # vjera -> vera, djeca -> deca, gdje -> gde
FUTURE = re.compile(r"\b(\w+?[aeiou])t (ću|ćeš|će|ćemo|ćete)\b", re.I)  # radit ću -> radiću


def _match_case(src: str, out: str) -> str:
    if src.isupper() and len(src) > 1:
        return out.upper()
    if src[:1].isupper():
        return out[:1].upper() + out[1:]
    return out


def _normalise_word(w: str) -> str:
    lw = w.lower()
    if lw in WORD_MAP:
        return _match_case(w, WORD_MAP[lw])
    if _keeps_ije(lw):
        return w
    out = lw
    if out.startswith(LJE_JAT_PREFIXES):
        out = out.replace("lje", "le", 1)
    out = RULE_IJE.sub("e", out)
    if JAT_SPIJ.match(out) and out.endswith("ije"):   # word-final: uspije -> uspe
        out = out[:-3] + "e"
    out = RULE_JE.sub("e", out)
    return _match_case(w, out) if out != lw else w


SENTENCE_START = re.compile(r"(?:^|[.!?:;…\"'(\[–—-]|[.!?…][\"')\]])\s*$")


def _is_proper_noun(text: str, start: int, word: str) -> bool:
    """A capitalised word inside a sentence is taken as a name (Butkove Stijene, sa Lijeske) and
    left unchanged. Capitalised words after sentence or dialogue punctuation are still converted."""
    if not word[:1].isupper() or (word.isupper() and len(word) > 1):
        return False
    return not SENTENCE_START.search(text[max(0, start - 4):start])


def normalise_variant(text: str) -> str:
    text = FUTURE.sub(lambda m: m.group(1) + m.group(2), text)
    return re.sub(r"\w+", lambda m: m.group(0) if _is_proper_noun(text, m.start(), m.group(0))
                  else _normalise_word(m.group(0)), text)


# ------------------------------------------------------------------ detection
IJEK = {"vrijeme", "gdje", "ovdje", "ondje", "riječ", "riječi", "dijete", "djeca", "djece", "mjesto", "mjesta",
        "lijepo", "lijep", "lijepa", "prije", "uvijek", "vidjeti", "bijelo", "bijela", "cijeli", "cijelo",
        "cijela", "vjerovatno", "vjerojatno", "mjesec", "pjesma", "dvije", "sjećam", "sjetio", "htio", "htjela"}
EKAV = {"vreme", "gde", "ovde", "onde", "reč", "reči", "dete", "deca", "dece", "mesto", "mesta",
        "lepo", "lep", "lepa", "pre", "uvek", "videti", "belo", "bela", "celi", "celo",
        "cela", "verovatno", "mesec", "pesma", "dve", "sećam", "setio", "hteo", "htela"}


def ijekavian_share(text: str) -> float:
    words = re.findall(r"\w+", text.lower())
    i = sum(w in IJEK for w in words)
    e = sum(w in EKAV for w in words)
    return i / (i + e) if i + e else 0.0
