"""Draft clinical annotation guide v0.1 (Dutch) - single source for the .md/.json export and both workbooks.

Run: python src/guide.py  -> guidelines/handleiding_v0.1.json and guidelines/handleiding_v0.1.md
The original v0.1 files are never overwritten by later versions; revisions get a new version number
and an entry in guidelines/revisies.md.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.1"
STATUS = "CONCEPT — ter beoordeling door de pediaters; niet klinisch gevalideerd"
ACCESS_DATE = "2026-12-02"

SOURCES = [
    {"id": "NTS-WEB", "titel": "Nederlandse Triage Standaard — 'Wat is NTS?' (zes urgenties)",
     "url": "https://www.de-nts.nl/home/wat-is-nts/", "versie": "geen versie of datum vermeld op de pagina",
     "geraadpleegd": ACCESS_DATE, "archief": "guidelines/bronnen/nts_wat_is_nts.html"},
    {"id": "NTS-WW", "titel": "Werkwijze NTS",
     "url": "https://www.de-nts.nl/app/uploads/2025/05/Werkwijze-NTS-april_25.pdf", "versie": "versie april 2025",
     "geraadpleegd": ACCESS_DATE, "archief": "guidelines/bronnen/Werkwijze-NTS-april_25.pdf"},
    {"id": "NICE", "titel": "NICE NG143 — Fever in under 5s: assessment and initial management",
     "url": "https://www.nice.org.uk/guidance/ng143/chapter/Recommendations",
     "versie": "gepubliceerd 7 november 2019, laatst bijgewerkt 26 november 2021 (laatst herzien 30 april 2025)",
     "geraadpleegd": ACCESS_DATE, "archief": "guidelines/bronnen/nice_ng143_recommendations.html"},
]

SETTING = [
    "U beoordeelt uitsluitend het eerste geschreven bericht van de ouder of verzorger en de getoonde leeftijd van het kind, vóór eventuele vervolgvragen.",
    "Ga niet uit van observaties, metingen of antwoorden die niet in het bericht staan. Wat niet vermeld is, is onbekend — niet afwezig.",
    "De urgentie gaat over hoe snel een zorgverlener het kind zou moeten beoordelen, niet over de diagnose.",
    "De handleiding is een projectconcept voor onderzoeksdoeleinden. Het is geen klinische richtlijn.",
]

# Project scale. NTS gives no binding response times; the 'tijd' column quotes NTS-WW p.6 as indicative only.
URGENCY = [
    {"code": "U1", "naam": "Levensbedreigend", "nts": "NTS U0 + U1",
     "definitie": "Uitval of instabiliteit van vitale functies (ABCD): direct levensgevaar. Onmiddellijk/zo snel mogelijk hulp (112).",
     "nts_tijd": "U0 'Onmiddellijk', U1 'Zo snel mogelijk' (NTS-WW, indicatief)",
     "voorbeeld": "“Ons zoontje van 10 maanden is helemaal slap, zijn lippen zien blauw en hij reageert niet meer als ik hem roep.”"},
    {"code": "U2", "naam": "Spoed", "nts": "NTS U2",
     "definitie": "Bedreiging van vitale functies of reëel risico op orgaanschade; snelle beoordeling nodig.",
     "nts_tijd": "'Binnen een uur' (NTS-WW, indicatief)",
     "voorbeeld": "“Mijn dochter van 2 maanden heeft 38,4 gemeten onder den oksel en drinkt slechter dan anders.”"},
    {"code": "U3", "naam": "Dringend", "nts": "NTS U3",
     "definitie": "Reële kans op schade (of humane redenen, zoals veel pijn of ongerustheid) als beoordeling lang uitblijft.",
     "nts_tijd": "'Binnen enige uren' (NTS-WW, indicatief)",
     "voorbeeld": "“Onze gast van 7 jaar heeft sinds vanmiddag pijn bij het plassen en 38,9 koorts, hij drinkt wel nog goed.”"},
    {"code": "U4", "naam": "Niet dringend", "nts": "NTS U4",
     "definitie": "Verwaarloosbare kans op schade; beoordeling binnen ongeveer een etmaal volstaat.",
     "nts_tijd": "'Binnen een etmaal' (NTS-WW, indicatief)",
     "voorbeeld": "“Ze is 4 jaar en klaagt al twee dagen van oorpijn, geen koorts, ze speelt en eet normaal.”"},
    {"code": "U5", "naam": "Advies / zelfzorg", "nts": "NTS U5",
     "definitie": "Geen kans op schade; advies of zelfzorg volstaat, eventueel later contact met de huisarts.",
     "nts_tijd": "'Volgende werkdag' (NTS-WW, indicatief)",
     "voorbeeld": "“Hoeveel paracetamol mag mijn zoon van 6 (22 kilo) nemen? Hij heeft wat verkoudheid, verder is hij goed.”"},
]

URGENCY_NOTES = [
    "Projectkeuze: NTS U0 (reanimatie) en NTS U1 (levensbedreigend) zijn samengevoegd tot project-U1. Dit is een projectspecifieke keuze, geen onderdeel van de NTS.",
    "De NTS definieert zelf geen exacte responstijden (NTS-WW, p. 6); de tijdsaanduidingen zijn alleen indicatief.",
    "‘Niet betrouwbaar te bepalen’ is een aparte beoordelingsuitkomst wanneer het bericht geen verdedigbare keuze tussen U1–U5 toelaat. Het is géén zesde urgentiecategorie.",
    "Een alarmsymptoom is een aandachtspunt, geen automatische urgentie. De urgentie volgt uit uw klinisch oordeel over het geheel van bericht en leeftijd.",
    "Hevige pijn: volgens NTS-WW (p. 6) is hevige pijn ‘in de meeste ingangsklachten een U2 urgentie’.",
]

STATUS_RULES = [
    {"status": "Aanwezig", "uitleg": "Het symptoom wordt vermeld of wordt duidelijk ondersteund door het bericht."},
    {"status": "Expliciet afwezig", "uitleg": "De ouder ontkent het symptoom uitdrukkelijk (bv. “geen vlekjes”, “ze drinkt wel goed”)."},
    {"status": "Niet vermeld / onbekend", "uitleg": "Niet vastgesteld en niet ontkend. Dit is géén afwezigheid en wordt niet ingevuld."},
]

INFO_RULES = [
    "`voldoende_informatie` (Ja/Nee) beoordeelt u los van de urgentie: is er genoeg informatie om de urgentie verantwoord vast te leggen?",
    "Ontbrekende details kunnen samengaan met een duidelijk spoedsignaal (bv. ‘Nee’ én U1).",
    "Symptoomlijsten: noteer enkel relevante codes, gescheiden door ‘;’ (bv. ‘A05; A09’). Vul ‘Geen’ in als er geen relevante symptomen aanwezig of expliciet afwezig zijn. Leeg betekent ‘nog niet ingevuld’, niet ‘Geen’.",
    "Een alarmsymptoom dat niet in de lijst staat, mag u als vrije tekst noteren (bv. ‘ANDER: …’).",
]

NICE_SCOPE = ("NICE NG143 gaat over koorts zonder duidelijke oorzaak bij kinderen jonger dan 5 jaar. Ze dekt niet alle klachten "
              "en niet de hele leeftijdsrange 0–16 jaar. Regels buiten die reikwijdte zijn gemarkeerd als "
              "‘Klinische aanvulling nodig — pediater’ en vragen uw beoordeling.")

SUPPL = "Klinische aanvulling nodig — pediater"
# code, name, caregiver wording, age/context rule, threshold (source-supported only), source
ALARM = [
    ("A01", "Verminderd bewustzijn / moeilijk wekbaar", "“hij wordt bijna niet wakker”, “ze valt direct terug in slaap”, “suf”, “reageert amper”",
     "Alle leeftijden. NICE: rood = wordt niet wakker of blijft niet wakker; oranje = enkel wakker na langdurige prikkeling.", "—", "NICE 1.2.5, 1.2.6, tabel 2 (koorts, <5 j); andere leeftijden/contexten: " + SUPPL),
    ("A02", "Ernstige ademnood", "“hij kreunt bij elke ademhaling”, “ge ziet zijn ribben intrekken”, “neusvleugels gaan open en toe”",
     "Alle leeftijden. NICE rood: kreunen, matige/ernstige intrekkingen; oranje: neusvleugelen.", "—", "NICE 1.2.5, 1.2.6, tabel 2; >5 j of zonder koorts: " + SUPPL),
    ("A03", "Snelle ademhaling", "“ze ademt heel snel”, “hijgt de hele tijd”, “ik heb 65 ademhalingen per minuut geteld”",
     "Ouders tellen zelden; enkel als drempel als een telling vermeld wordt.", "NICE tachypneu: >60/min (0–5 mnd), >50/min (6–12 mnd), >40/min (>12 mnd); >60/min = rood", "NICE 1.2.22, tabel 2, tabel 3; >5 j: " + SUPPL),
    ("A04", "Bleek, grauw, gemarmerd of blauw", "“hij ziet grauw”, “blauwe lippen”, “vlekkerig gemarmerd vel”, “lijkbleek”",
     "NICE rood: bleek/gemarmerd/asgrauw/blauw; oranje: bleekheid gemeld door ouder.", "—", "NICE 1.2.5, 1.2.6, tabel 2"),
    ("A05", "Niet-wegdrukbare vlekjes", "“rode puntjes die niet weggaan als ik er een glas op druk”, “paarse vlekken”",
     "Vooral relevant samen met koorts of ziek kind.", "NICE: letsels >2 mm (purpura) als bijkomend kenmerk", "NICE 1.2.18, tabel 2, tabel 3; zonder koorts: " + SUPPL),
    ("A06", "Nekstijfheid", "“hij kan zijn hoofd niet naar voren buigen”, “stijve nek”, “nekpijn bij bewegen”",
     "Klassieke tekens zijn bij zuigelingen vaak afwezig (NICE 1.2.20).", "—", "NICE 1.2.19, 1.2.20, tabel 2"),
    ("A07", "Bolle fontanel", "“het zachte plekje op zijn hoofd staat bol”",
     "Enkel bij zuigelingen met open fontanel; leeftijdsgrens: " + SUPPL + ".", "—", "NICE 1.2.5, 1.2.19"),
    ("A08", "Stuip / convulsie", "“hij schokte met armen en benen”, “ogen draaiden weg”, “ze reageerde niet en trok met één arm”",
     "NICE rood: status epilepticus, focale aanvallen, focale neurologische tekens. Eerste koortsstuip of kort gegeneraliseerd insult: " + SUPPL + ".", "Geen duurdrempel opgenomen (niet uit bronnen overgenomen)", "NICE tabel 2, 1.2.19, 1.2.21, 1.7.3"),
    ("A09", "Koorts bij jonge zuigeling", "“38,2 gemeten bij onzen baby van 6 weken”",
     "Leeftijd en gemeten temperatuur samen beoordelen. NICE wijst erop dat sommige vaccinaties koorts geven bij <3 mnd.", "<3 mnd en ≥38 °C = rood; 3–6 mnd en ≥39 °C = minstens oranje", "NICE 1.2.12, 1.2.13, tabel 2"),
    ("A10", "Tekenen van uitdroging", "“bijna geen natte pampers”, “droge mond”, “huilt zonder tranen”, “ingevallen ogen”, “ingevallen fontanel”",
     "Vooral relevant bij braken/diarree of slecht drinken. NICE oranje: droge slijmvliezen, minder plassen; rood: verminderde huidturgor.", "—", "NICE 1.2.6, 1.2.16, 1.7.2, tabel 2; >5 j: " + SUPPL),
    ("A11", "Slecht drinken bij zuigeling", "“hij drinkt nog maar de helft van zijn flesjes”, “wil niet meer aan de borst”",
     "Zuigelingen. NICE oranje: slecht drinken bij zuigelingen.", "Geen hoeveelheidsdrempel in de bron", "NICE 1.2.6, tabel 2"),
    ("A12", "Zwak, hoog of aanhoudend huilen", "“hij huilt heel hoog en raar”, “kreunend zwak huiltje”, “blijft maar huilen, niet te troosten”",
     "Vooral zuigelingen en jonge kinderen.", "—", "NICE 1.2.5, tabel 2"),
    ("A13", "Verminderde reactie op omgeving", "“ze lacht niet meer”, “kijkt door mij heen”, “ligt de hele dag lusteloos in de zetel”",
     "NICE rood: geen reactie op sociale prikkels; oranje: niet normaal reageren, niet lachen, minder actief.", "—", "NICE 1.2.5, 1.2.6, tabel 2"),
    ("A14", "Koorts 5 dagen of langer", "“hij heeft nu al vijf dagen koorts”",
     "Bij koorts ≥5 dagen: denk aan ziekte van Kawasaki (rode ogen, rode lippen, gezwollen handen/voeten, uitslag).", "≥5 dagen", "NICE 1.2.14, 1.2.25, tabel 2"),
    ("A15", "Zwelling ledemaat/gewricht of niet steunen", "“hij wil niet meer op zijn been staan”, “knie is dik en warm”, “gebruikt zijn arm niet”",
     "NICE oranje (bij koorts). Na trauma of zonder koorts: " + SUPPL + ".", "—", "NICE 1.2.24, tabel 2"),
    ("A16", "Gallig (groen) braken", "“hij braakt groen”, “groen-geel slijm overgegeven”",
     "Vooral relevant bij zuigelingen en jonge kinderen.", "—", SUPPL),
    ("A17", "Bloed in braaksel of ontlasting", "“bloed in zijn kaka”, “gelei-achtige rode stoelgang”, “bruin-zwart braaksel”",
     "Context (hoeveelheid, buikpijn, algemene toestand) bepaalt het belang.", "—", SUPPL),
    ("A18", "Hevige pijn", "“hij ligt te kronkelen van de buikpijn”, “pijn aan zijn ballekes”, “ze kan niet praten van de pijn”",
     "Alle leeftijden; omvat bv. hevige buikpijn en acute testikelpijn. NTS: hevige pijn is ‘in de meeste ingangsklachten een U2 urgentie’.", "—", "NTS-WW p. 6 (algemeen); klachtspecifieke regels: " + SUPPL),
    ("A19", "Hoofdletsel met alarmkenmerken", "“na de val even buiten westen”, “sindsdien al drie keer overgegeven”, “raar aan het doen na de val”",
     "Na val of klap op het hoofd.", "Geen drempel opgenomen (geen gecontroleerde bron in dit project)", SUPPL),
    ("A20", "Tekenen van anafylaxie", "“lippen en tong zwellen op na de nootjes”, “galbulten en hij piept”",
     "Na mogelijk allergeen (voeding, insectensteek, medicatie).", "—", SUPPL),
    ("A21", "Inname van mogelijk schadelijke stof", "“heeft van de vaatwastabletten gegeten”, “een strip van mijn pillen leeg gevonden”, “knoopbatterij ingeslikt”",
     "Alle leeftijden; bij adolescenten ook opzettelijke inname.", "—", SUPPL),
    ("A22", "Uitingen van suïcidaliteit of zelfbeschadiging", "“ze zegt dat ze er niet meer wil zijn”, “sneetjes in haar armen gevonden”",
     "Vooral (pre)adolescenten.", "—", SUPPL),
    ("A23", "Stridor, kwijlen of niet kunnen slikken", "“gierend geluid bij inademen”, “hij kwijlt en kan zijn speeksel niet doorslikken”",
     "Alle leeftijden; ook na mogelijk ingeslikt voorwerp.", "—", SUPPL),
]
ALARM_FIELDS = ["code", "naam", "bewoording_ouder", "leeftijd_context", "drempel", "bron"]

REVIEW_FIELD = {"veld": "Beoordeling_handleiding", "keuzes": ["Akkoord", "Aanpassen"],
                "uitleg": "Kies ‘Akkoord’ als u de handleiding in haar geheel aanvaardt. Kies ‘Aanpassen’ en vul enkel de correctiekolom in bij regels die u wilt wijzigen. Ongewijzigde regels hoeft u niet afzonderlijk goed te keuren."}


def as_dict():
    return {"versie": VERSION, "status": STATUS, "setting": SETTING, "urgentieschaal": URGENCY,
            "urgentie_opmerkingen": URGENCY_NOTES, "symptoomstatus": STATUS_RULES,
            "voldoende_informatie_en_invoer": INFO_RULES, "reikwijdte_nice": NICE_SCOPE,
            "alarmsymptomen": [dict(zip(ALARM_FIELDS, a)) for a in ALARM], "bronnen": SOURCES,
            "beoordeling": REVIEW_FIELD}


def to_markdown(d):
    L = [f"# Annotatiehandleiding pediatrische triage — versie {d['versie']}", "", f"**{d['status']}**", "",
         "## 1. Setting", *[f"- {s}" for s in d["setting"]], "",
         "## 2. Urgentieschaal (project U1–U5)", "", "| Code | Naam | NTS | Definitie | NTS-tijd | Voorbeeld |", "|---|---|---|---|---|---|"]
    L += [f"| {u['code']} | {u['naam']} | {u['nts']} | {u['definitie']} | {u['nts_tijd']} | {u['voorbeeld']} |" for u in d["urgentieschaal"]]
    L += ["", *[f"- {n}" for n in d["urgentie_opmerkingen"]], "", "## 3. Status van symptomen", ""]
    L += [f"- **{s['status']}**: {s['uitleg']}" for s in d["symptoomstatus"]]
    L += ["", "## 4. Voldoende informatie en invoer", *[f"- {s}" for s in d["voldoende_informatie_en_invoer"]], "",
          "## 5. Alarmsymptomen", "", d["reikwijdte_nice"], "",
          "| Code | Naam | Bewoording ouder | Leeftijd/context | Drempel | Bron |", "|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(a[f] for f in ALARM_FIELDS) + " |" for a in d["alarmsymptomen"]]
    L += ["", "## 6. Bronnen", ""]
    L += [f"- **{s['id']}** — {s['titel']}. {s['url']} — {s['versie']}; geraadpleegd {s['geraadpleegd']}; archief: `{s['archief']}`" for s in d["bronnen"]]
    L += ["", "## 7. Beoordeling van deze handleiding", "", d["beoordeling"]["uitleg"], ""]
    return "\n".join(L)


if __name__ == "__main__":
    d = as_dict()
    out = ROOT / "guidelines"
    json.dump(d, open(out / f"handleiding_v{VERSION}.json", "w"), ensure_ascii=False, indent=1)
    open(out / f"handleiding_v{VERSION}.md", "w").write(to_markdown(d))
    print(len(ALARM), "alarm signs")
