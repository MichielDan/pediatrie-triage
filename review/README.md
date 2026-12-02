# Kandidaat-referentieset pediatrische triage — annotatiepakket

**Status (2 december 2026):** kandidaat-onderzoeksmateriaal. De casussen, AI-voorstellen, de handleiding (versie 0.1) en de kostenmatrix zijn **niet klinisch gevalideerd**. De set wordt pas klinisch beoordeeld nadat de pediaters hun beoordelingen effectief hebben ingevuld en, waar nodig, na adjudicatie.

## Wat u ontvangt

| Bestand | Voor | Inhoud |
|---|---|---|
| `triage_pediater_1.xlsx` | Pediater 1 | Kostenmatrix (voorstel), handleiding v0.1, 200 testcasussen |
| `triage_pediater_2.xlsx` | Pediater 2 | Handleiding v0.1 (identiek), dezelfde 50 blinde casussen |
| `dev_pediater.xlsx` | Een pediater | 50 devcasussen (AI-ondersteund) |

Kleuren: **blauw** = AI-voorstel (alleen lezen), **geel** = door u in te vullen, **grijs** = niet van toepassing in die rij. Een leeg veld betekent altijd ‘nog niet beoordeeld’.

## Stappen voor pediater 1

1. **Handleiding** (`Handleiding_Alarmsymptomen`): lees ze en kies één keer `Akkoord` of `Aanpassen` bij `Beoordeling_handleiding`. Vul enkel de correctiekolom in bij regels die u wilt wijzigen.
2. **Kostenmatrix** (`Kostenmatrix_Voorstel`): pas waarden rechtstreeks aan en kies één keer `Akkoord` of `Aanpassen`.
3. **De 50 blinde casussen eerst** (`Testset_200`, filter `beoordelingswijze` = `Blind (onafhankelijk)`): vul zelfstandig urgentie, aanwezige en expliciet afwezige alarmsymptomen en voldoende informatie in. Alleen deze 50 vragen volledige eigen invoer.
4. **De 150 AI-ondersteunde casussen:** klopt het voorstel, kies dan alleen `Akkoord`. Wilt u iets wijzigen, vul enkel het betreffende correctieveld in en kies `Aangepast`. Gebruik `Niet beoordeelbaar` bij een onbruikbare of tegenstrijdige casus.

## Stappen voor pediater 2

1. Lees de handleiding (identieke inhoud en versie 0.1) en kies één keer `Akkoord` of `Aanpassen`.
2. Beoordeel de 50 blinde casussen in `Testset_50_Blind` zelfstandig. Dit werkboek bevat geen AI-voorstellen, geen beoogde urgenties en geen beoordelingen van pediater 1.

**Voor beide pediaters:** overleg niet over individuele casussen en deel geen labels voordat jullie allebei de 50 blinde casussen hebben afgerond. Beide pediaters gebruiken dezelfde afgesproken versie van de handleiding. Komt er een herziening, dan wordt het origineel (v0.1) bewaard en krijgt de nieuwe versie een nieuw nummer in `guidelines/revisies.md`.

## Devset (`dev_pediater.xlsx`)

Dit volgt dezelfde werkwijze als de AI-ondersteunde testcasussen: één expliciete `Akkoord` volstaat, of u vult enkel de correctievelden in en kiest `Aangepast`. De devset gebruikt dezelfde handleiding v0.1.

## Invulregels

- Urgentie: `U1`–`U5`, of `Niet betrouwbaar te bepalen`. Dat laatste is een aparte uitkomst, géén zesde categorie.
- Alarmsymptomen: codes `A01`–`A23`, gescheiden door `;` (bv. `A05; A09`). Vul `Geen` in als er niets van toepassing is; leeg is niet hetzelfde als `Geen`.
- Een symptoom dat niet vermeld wordt, is onbekend en niet afwezig. Onder ‘expliciet afwezig’ valt enkel wat de ouder uitdrukkelijk ontkent.
- `voldoende_informatie` (Ja/Nee) staat los van de urgentie. ‘Nee’ kan samengaan met U1.

## Samenstelling

- **Test:** 200 casussen (`TEST-001`…`TEST-200`), 40 per beoogde urgentie U1–U5. Daarvan zijn er 50 blind en gedeeld (10 per beoogde urgentie, seed 42); de andere 150 zijn AI-ondersteund.
- **Dev:** 50 casussen (`DEV-001`…`DEV-050`), 10 per beoogde urgentie.
- De **beoogde urgentie** was enkel een generatiedoel. Ze is nooit het referentielabel en staat in geen enkel werkboek. Uw labels hoeven die verdeling niet te volgen.
- Het gaat om een gebalanceerde synthetische benchmark. Ze schat geen echte prevalentie en is geen bewijs van klinische veiligheid.

## Herkomst

- **Persona's:** `nvidia/Nemotron-Personas-Belgium`, split `nl_BE`, revisie `b13368c38c5667c9b8b035accaf0d2b3298b38b3`. Er zijn 320 uuid's gereserveerd (200 test, 50 testreserve, 50 dev, 20 devreserve); de overige 299.680 staan in `data/train_personas.jsonl`. Er is geen overlap, en dat is op schijf gecontroleerd (`data/persona_assignments.json`). Er werden geen reserves gebruikt.
- **Generatie:** vignetten en AI-voorstellen zijn rechtstreeks geschreven door `claude-opus-5-5` (Anthropic) in een interactieve Claude Code-sessie op 2-12-2026. Er is geen API gebruikt, dus samplingparameters zijn niet ingesteld of bekend. De ruwe uitvoer is bevroren in `data/generation/raw/`. Zie `data/generation/provenance.json` en `case_plan.json`. De stijlkenmerken zijn onafhankelijk van de beoogde urgentie getrokken.
- **Bronnen van de handleiding:** NTS (website en ‘Werkwijze NTS’, versie april 2025) en NICE NG143 (laatst bijgewerkt 26-11-2021), geraadpleegd op 2-12-2026 en gearchiveerd in `guidelines/bronnen/`. NG143 gaat enkel over koorts bij kinderen jonger dan 5 jaar. Regels daarbuiten zijn gemarkeerd als ‘Klinische aanvulling nodig — pediater’.

## Lekkagecontrole

Er zijn 0 exacte duplicaten gevonden (na normalisatie). Semantische gelijkenis is gemeten met `paraphrase-multilingual-MiniLM-L12-v2` (cosine, drempel 0,80). Dat leverde 46 gemarkeerde paren op, die allemaal handmatig gelezen zijn. Het gaat telkens om verschillende onderliggende casussen; er zijn geen parafrasen tussen test en dev en er was geen vervanging nodig. Details en beperkingen staan in `data/leakage_report.json`. Cosinusgelijkenis bewijst niet dat lekkage volledig afwezig is. Voor toekomstige trainingsdata: `python src/leakage_check.py --candidates <bestand>`.

De ongeblinde testmetadata (`data/test_metadata.json`) worden gescheiden van de werkboeken bewaard. Testcasussen en -labels worden nooit gebruikt voor ontwikkeling, prompt-tuning, training of retrieval.

## Verwerking na terugkomst (projectteam)

`python src/process_reviews.py --p1 … --p2 … --dev …`

- Een lege status geldt nooit als akkoord.
- Bij `Akkoord` wordt het voorstel het door een clinicus beoordeelde label.
- Bij `Aangepast` worden enkel de ingevulde correcties toegepast. Een lege correctie betekent ‘ongewijzigd’; `Geen` betekent een lege symptomenlijst.
- `Aangepast` zonder correctie en `Niet beoordeelbaar` worden gemarkeerd ter verduidelijking. Er wordt dan geen label toegekend.
- Originele voorstellen, beide onafhankelijke beoordelingen, correcties en beoordelingswijze blijven bewaard. Adjudicatie komt apart in `data/adjudication.json`.
- **Overeenstemming (enkel de 50 blinde casussen, vóór consensus):** lineair gewogen Cohen’s κ en ruwe overeenstemming voor urgentie op de paren waarin beide pediaters U1–U5 gaven. Het aantal casussen in κ en het aantal `Niet betrouwbaar te bepalen`-uitkomsten worden apart gerapporteerd. Symptoomovereenstemming (Jaccard en κ per code) wordt los daarvan berekend. Er wordt niets berekend zolang niet alle onafhankelijke beoordelingen binnen zijn.
- Modelprestaties worden apart gerapporteerd voor de 50 blinde en de 150 AI-ondersteunde casussen.

## Beperkingen

- Alle casussen zijn synthetisch en geschreven door één taalmodel, dat ook de voorstellen schreef. Gedeelde blinde vlekken zijn daardoor mogelijk.
- Bij de 150 AI-ondersteunde casussen is verankering aan het voorstel mogelijk. Daarom worden die apart van de blinde casussen gerapporteerd.
- Een deel van de persona’s woont in Brussel of Wallonië. De stem is altijd Vlaams geschreven; de persona bepaalde alleen de context.
- Drempels zijn uitsluitend uit de bronnen overgenomen. Waar geen bron was, is een drempel weggelaten in plaats van verzonnen.
