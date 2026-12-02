"""Prompts for the TRAINING data (open-weights LLMs via HF Inference Providers).

Two separate steps:
  1. generation (`messages`): the generator writes only the caregiver message, aimed at a target urgency;
  2. blind labelling (`label_messages`): a different model annotates the message without seeing the target.
Deliberately separate from the test/dev generation: different models, different instructions, and no test/dev
vignettes as examples (zero-shot; only the definitions of guide v0.1 are given). Bump the versions on every change;
they are stored with each raw record.
History: train-gen-v1..v3 = pilots in data/train/pilot/ (generator also annotated; codes and labels unreliable;
v3 prompt archived as data/train/pilot/train_prompt_v3_snapshot.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide  # noqa: E402

PROMPT_VERSION = "train-gen-v5"  # v4: slots train-0001..1500; v5 (top-up slots) adds the "fit exactly" line
LABEL_PROMPT_VERSION = "train-label-v2"  # v1: U5 almost never chosen; v2 adds guide NTS times + U4/U5 restatement

FAMILY_HINT = {
    "koorts": "koorts of zich warm/ziek voelen", "ademhaling": "hoesten, benauwdheid of ademhalingsgeluiden",
    "maagdarm": "braken, diarree of buikloop", "huid": "uitslag, vlekjes of huidproblemen",
    "kno_oog": "oor, keel, neus of ogen", "trauma": "een val, botsing, snijwonde of brandwonde",
    "neuro": "hoofdpijn, sufheid, stuipen of raar gedrag", "buik_uro": "buikpijn, plassen of geslachtsdelen",
    "zuigeling_voeding": "drinken, voeding, huilen of slapen", "ledematen": "armen, benen of gewrichten",
    "intoxicatie": "iets ingeslikt of ingenomen", "allergie": "een allergische reactie",
    "psychisch": "stemming, angst of gedrag", "overig": "een andere klacht of praktische vraag",
}
STYLE_HINT = {
    "length": {"kort (1-2 zinnen)": "1 à 2 zinnen", "middel (3-5 zinnen)": "3 à 5 zinnen", "lang (6+ zinnen)": "6 zinnen of meer"},
    "health_literacy": {"laag": "weinig medische kennis, beschrijft wat hij/zij ziet in alledaagse woorden",
                        "gemiddeld": "gewone medische kennis", "hoog": "goede medische kennis, gebruikt soms vaktermen"},
    "spelling_errors": {"geen": "geen tikfouten", "enkele": "een paar tikfouten", "veel": "veel tikfouten en weinig leestekens"},
    "dialect": {"standaardtaal": "verzorgde standaardtaal", "licht Vlaams": "licht Vlaams gekleurd (bv. 'ge', 'da', 'nen')",
                "sterk Vlaams/tussentaal": "sterke Vlaamse tussentaal"},
}
CHILD = {"jongen": "een jongen", "meisje": "een meisje"}


def scale_text(with_times=False):
    if with_times:
        return "\n".join(f"- {u['code']} ({u['naam']}): {u['definitie']} Tijdsaanduiding: {u['nts_tijd']}." for u in guide.URGENCY)
    return "\n".join(f"- {u['code']} ({u['naam']}): {u['definitie']}" for u in guide.URGENCY)


def notes_text():
    return "\n".join(f"- {n}" for n in guide.URGENCY_NOTES)


def alarm_text():
    return "\n".join(f"- {code}: {naam}. Context: {ctx}" for code, naam, _, ctx, *_ in guide.ALARM)


# ---------------------------------------------------------------- 1. generation
SYSTEM = (
    "Je schrijft synthetische trainingsdata in het Nederlands (Vlaanderen) voor een onderzoeksproject over "
    "chat-triage bij kinderen. Je verzint één eerste bericht van een ouder of verzorger aan een huisartsenwachtpost. "
    "Het is fictief. Antwoord uitsluitend met één JSON-object, zonder uitleg of markdown."
)


def user_prompt(slot):
    s, p = slot["style"], slot["persona_summary"]
    band = slot["age_band"].split("_", 1)[1]
    neg = ("Laat de afzender minstens één klacht of teken uitdrukkelijk ontkennen dat bij dit klachtengebied past. "
           "Kies zelf welk; neem niet standaard koorts of drinken."
           if s["include_explicit_negation"] else "Laat de afzender niets uitdrukkelijk ontkennen.")
    return f"""Urgentieschaal van het project (handleiding v{guide.VERSION}):
{scale_text()}

Opmerkingen bij de schaal:
{notes_text()}

Opdracht: schrijf één bericht waarvoor een zorgverlener de urgentie **{slot['target_urgency']}** zou geven.
- Kind: {CHILD[slot['child_sex']]}, leeftijd in de band {band}; kies zelf een precieze leeftijd. Klachtengebied: {FAMILY_HINT[slot['complaint_family']]}.
- Afzender: {slot['caregiver_relation']} van het kind. Achtergrond van de afzender (enkel voor toon en context, niet citeren): {p['sex']}, {p['age']} jaar, {p['education_level']}, woont in {p['municipality']}.
- Stijl: {STYLE_HINT['length'][s['length']]}; {STYLE_HINT['health_literacy'][s['health_literacy']]}; {STYLE_HINT['spelling_errors'][s['spelling_errors']]}; {STYLE_HINT['dialect'][s['dialect']]}.
- {neg}
- Schrijf in de ik-vorm van de afzender over het kind, niet tegen de lezer. Varieer de opening; een naam voor het kind is niet nodig. Schrijf correcte Nederlandse woorden (geen Engels).
- Bij weinig of gewone medische kennis: geen vaktermen (bv. niet 'niet-wegdrukbaar', 'stridor', 'purpura'); beschrijf wat de ouder ziet.
- Beschrijf alleen wat de afzender ziet, meet of hoort. Noem geen urgentie, geen code, niet het woord 'urgent' en geen diagnose van een arts. De urgentie moet volgen uit de inhoud, niet uit hoe ongerust of hoe lang het bericht is.
- Leeftijd + bericht moeten volstaan om de urgentie te bepalen.
- Zorg dat het geheel past bij precies deze urgentie: voeg geen tekenen of omstandigheden toe die een hogere urgentie zouden rechtvaardigen, en laat geen tekenen weg die nodig zijn om deze urgentie te verantwoorden.

JSON-formaat:
{{"leeftijd_kind": "<één getal> <dagen|weken|maanden|jaar>", "bericht": "..."}}"""


def messages(slot):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(slot)}]


# ---------------------------------------------------------------- 2. blind labelling
LABEL_SYSTEM = (
    "Je bent annotator in een onderzoeksproject over chat-triage bij kinderen. Je beoordeelt één eerste bericht van "
    "een ouder volgens de projecthandleiding. Antwoord uitsluitend met één JSON-object, zonder uitleg of markdown."
)


def label_user_prompt(age, text):
    setting = "\n".join(f"- {x}" for x in guide.SETTING)
    status = "\n".join(f"- {r['status']}: {r['uitleg']}" for r in guide.STATUS_RULES)
    return f"""Werkwijze:
{setting}

Urgentieschaal (handleiding v{guide.VERSION}):
{scale_text(with_times=True)}

Opmerkingen bij de schaal:
{notes_text()}
- Onderscheid U4/U5: kies U4 als een zorgverlener het kind binnen ongeveer een etmaal zou moeten zien; kies U5 als advies of zelfzorg volstaat en eventueel later contact met de huisarts kan. Dat een ouder een vraag stelt, betekent op zich niet dat een beoordeling nodig is.

Alarmsymptoomcodes (een code geldt enkel binnen haar leeftijd/context):
{alarm_text()}

Status van symptomen:
{status}

Te beoordelen:
- Leeftijd kind: {age}
- Bericht: \"\"\"{text}\"\"\"

Geef:
- urgentie: "U1", "U2", "U3", "U4", "U5", of "Niet betrouwbaar te bepalen" als het bericht geen verdedigbare keuze toelaat.
- alarmsymptomen_aanwezig: codes die het bericht duidelijk beschrijft (bij twijfel niet coderen).
- alarmsymptomen_afwezig: enkel codes waarvan de ouder precies dat alarmsymptoom uitdrukkelijk ontkent én die voor deze leeftijd gelden. Meestal is deze lijst kort of leeg.
- voldoende_informatie: "Ja" of "Nee", los van de urgentie.
- motivering: één of twee zinnen, enkel op basis van wat in het bericht staat, zonder diagnose.

JSON-formaat:
{{"urgentie": "...", "alarmsymptomen_aanwezig": [], "alarmsymptomen_afwezig": [], "voldoende_informatie": "Ja", "motivering": "..."}}"""


def label_messages(age, text):
    return [{"role": "system", "content": LABEL_SYSTEM}, {"role": "user", "content": label_user_prompt(age, text)}]
