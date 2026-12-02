"""Prompt for the TRAINING-vignette generator (open-weights LLM via HF Inference Providers).

Deliberately separate from the test/dev generation: different generator model, different instructions, and no
test/dev vignettes as examples (zero-shot; only the definitions of guide v0.1 are given). Bump PROMPT_VERSION on
every change; it is stored with each raw generation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide  # noqa: E402

PROMPT_VERSION = "train-gen-v3"  # v1/v2: pilots only (v2: negation examples copied into nearly every message)

FAMILY_HINT = {
    "koorts": "koorts of zich warm/ziek voelen", "ademhaling": "hoesten, benauwdheid of ademhalingsgeluiden",
    "maagdarm": "braken, diarree of buikloop", "huid": "uitslag, vlekjes of huidproblemen",
    "kno_oog": "oor, keel, neus of ogen", "trauma": "een val, botsing, snijwonde of brandwonde",
    "neuro": "hoofdpijn, sufheid, stuipen of raar gedrag", "buik_uro": "buikpijn, plassen of geslachtsdelen",
    "zuigeling_voeding": "drinken, voeding, huilen of slapen bij een baby", "ledematen": "armen, benen of gewrichten",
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

SYSTEM = (
    "Je schrijft synthetische trainingsdata in het Nederlands (Vlaanderen) voor een onderzoeksproject over "
    "telefonische/chat-triage bij kinderen. Je verzint één eerste bericht van een ouder of verzorger aan een "
    "huisartsenwachtpost, plus de bijhorende annotatie. Het is fictief; gebruik geen echte namen van personen. "
    "Antwoord uitsluitend met één JSON-object, zonder uitleg of markdown."
)


def scale_text():
    lines = [f"- {u['code']} ({u['naam']}): {u['definitie']}" for u in guide.URGENCY]
    return "\n".join(lines)


def alarm_text():
    return "\n".join(f"- {code}: {naam}. Context: {ctx}" for code, naam, _, ctx, *_ in guide.ALARM)


def notes_text():
    return "\n".join(f"- {n}" for n in guide.URGENCY_NOTES)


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

Alarmsymptoomcodes (een code geldt enkel binnen haar leeftijd/context):
{alarm_text()}

Opdracht: schrijf één bericht waarvoor de juiste urgentie **{slot['target_urgency']}** is.
- Kind: leeftijd in de band {band}; kies zelf een precieze leeftijd. Klachtengebied: {FAMILY_HINT[slot['complaint_family']]}.
- Afzender: {slot['caregiver_relation']} van het kind. Achtergrond van de afzender (enkel voor toon en context, niet citeren): {p['sex']}, {p['age']} jaar, {p['education_level']}, woont in {p['municipality']}.
- Stijl: {STYLE_HINT['length'][s['length']]}; {STYLE_HINT['health_literacy'][s['health_literacy']]}; {STYLE_HINT['spelling_errors'][s['spelling_errors']]}; {STYLE_HINT['dialect'][s['dialect']]}.
- {neg}
- Schrijf in de ik-vorm van de afzender over het kind (hij/zij), niet tegen de lezer. Varieer de opening; een naam voor het kind is niet nodig. Schrijf volledige, correcte Nederlandse woorden (geen Engels).
- Bij weinig of gewone medische kennis: geen vaktermen (bv. niet 'niet-wegdrukbaar', 'stridor', 'purpura'); beschrijf wat de ouder ziet.
- Beschrijf alleen wat de ouder ziet, meet of hoort. Noem de urgentie, de code, het woord 'urgent' of een diagnose van een arts niet. De urgentie moet volgen uit de inhoud, niet uit hoe ongerust of hoe lang het bericht is.
- Het bericht moet op zichzelf staan: leeftijd + bericht volstaan om de urgentie te bepalen.

Annotatie (volgens de handleiding):
- alarmsymptomen_aanwezig: enkel codes die het bericht duidelijk beschrijft; bij twijfel niet coderen. Gewoon braken of diarree zonder tekenen van uitdroging is geen A10; lichte of matige pijn is geen A18.
- alarmsymptomen_afwezig: enkel codes waarvan de ouder precies dat alarmsymptoom uitdrukkelijk ontkent én die voor deze leeftijd gelden. 'Geen koorts' is dus geen A09 als het kind 6 maanden of ouder is; A11 geldt enkel voor zuigelingen. Niet vermeld is niet afwezig. Een lege lijst is goed.
- voldoende_informatie: "Ja" of "Nee", los van de urgentie.
- motivering: één of twee zinnen in het Nederlands waarom dit {slot['target_urgency']} is, op basis van wat in het bericht staat, zonder een diagnose te stellen.

JSON-formaat:
{{"leeftijd_kind": "<één getal> <dagen|weken|maanden|jaar>", "bericht": "...", "alarmsymptomen_aanwezig": ["A.."], "alarmsymptomen_afwezig": ["A.."], "voldoende_informatie": "Ja", "motivering": "..."}}"""


def messages(slot):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(slot)}]
