# Foutenanalyse: grpo op silver_val

103 casussen met gold, 3 seed(s). **77 foutcasussen** (urgentie of alarmcodes fout in minstens één seed), waarvan 47 met een urgentiefout en 38 consistent fout in elke seed.

| Type | casussen | consistent | gem. kost |
| --- | --- | --- | --- |
| Ernstige ondertriage (gold U1–U2, voorspeld minder dringend) | 9 | 6 | 24.3 |
| Andere ondertriage (minder dringend dan gold) | 13 | 6 | 8.2 |
| Overtriage (dringender dan gold) | 26 | 12 | 3.0 |
| Gemiste alarmcode(s) | 52 | 33 | 4.5 |
| Onterechte alarmcode(s) | 40 | 24 | 3.2 |
| Kandidaat buiten A01–A23 (nalezen) | 16 | 11 | 7.2 |
| Expliciet 'geen' in het bericht | 47 | 21 | 5.0 |
| '?' in het bericht | 8 | 3 | 3.5 |

Urgentiefouten (gold → voorspeld, over alle seeds):

| gold \ voorspeld | U1 | U2 | U3 | U4 | U5 |
| --- | --- | --- | --- | --- | --- |
| U1 |  | 7 | 1 |  |  |
| U2 | 12 |  | 6 | 2 |  |
| U3 | 1 | 14 |  | 7 |  |
| U4 |  |  | 10 |  | 12 |
| U5 |  |  |  | 3 |  |

Contexttags (buiten handleiding, 'geen', '?') zijn automatische kandidaten: nalezen en in de csv het handmatige fouttype invullen.

## Ernstige ondertriage (gold U1–U2, voorspeld minder dringend) (9)

**train-1641** · 3 weken · gold U2 A19 · voorspeld U3/U4/U4 (A19 / A19 / –) · kost 50

> Mijn zoontje is net van het verschoontafeltje gevallen, hij zat niet vast. Hij huilde even heel hard, maar dat is nu al wat gestopt en hij lacht terug. Ik denk niet dat hij ergens pijn heeft als ik hem optil, maar zijn hoofdje is wel een beetje gezwollen op één plek, zo'n bobbel. Hij spuugt niet en is niet suf, maar ik vind het toch maar vreemd.

Model: Het kind is gevallen en heeft een gezwollen plek op het hoofd, maar hij lacht terug en heeft geen pijn, waardoor een dringende beoordeling nodig is vanwege het risico op een hoofdletsel.

**train-0124** · 2 jaar · gold U1 A04,A10,A18 · voorspeld U2/U2/U2 (A04,A10,A18 / A04,A10,A18 / A04,A10,A18) · kost 40

> Mijn kleindochter is sinds vanmorgen heel bleek en heeft aanhoudende, hevige buikpijn. Ze krijst het uit van de pijn en ik zie dat haar buikje behoorlijk opgezet is. Ze heeft ook al vier keer overgegeven en ik krijg haar niet meer aan het drinken; ze weigert zelfs een slokje water. Ik maak me ernstige zorgen want ze is duidelijk erg ziek en reageert nauwelijks meer.

Model: Het kind heeft hevige buikpijn, is bleek, weigert water en heeft overgegeven, wat wijst op een ernstige situatie die snelle beoordeling nodig heeft.

**train-0293** · 8 maanden · gold U1 A02 · voorspeld U2/U1/U2 (A02 / A02 / A02,A03,A10) · kost 27

> Ze hoest echt heel hard, zo'n gierende hoest, en haar buikje gaat heel snel op en neer bij het ademen, ze zweet ook heel erg. Ze heeft geen koorts, dat nie, maar ik ben echt bang, want ze krijgt bijna geen lucht.

Model: Het kind heeft een ernstige hoest, een snel op en neer gaan buikje bij het ademen en zweet erg, wat wijst op een bedreiging van vitale functies en een reëel risico op orgaanschade.

## Andere ondertriage (minder dringend dan gold) (13)

**train-0306** · 3 weken · gold U4 A05 · voorspeld U5/U5/U5 (– / A05 / A05) · kost 15

> Ze heeft sinds gisteren rode vlekjes op haar buik en rug, ze lijkt er geen last van te hebben en drinkt en slaapt even goed als altijd.

Model: Het kind drinkt en slaapt even goed als altijd en heeft geen last van, waardoor de situatie niet direct zorgwekkend lijkt.

**train-0735** · 3 weken · gold U4 A05 · voorspeld U5/U5/U5 (– / A05 / A05) · kost 15

> Mijn dochter heeft sinds vanmorgen rode vlekjes over haar hele lichaam. Ze lijkt er geen last van te hebben en ze eet en drinkt even goed als altijd. Er is geen sprake van benauwdheid of moeite met ademhalen, maar ik vind het toch ongerustmakend. Ik heb haar vanmiddag een nieuw soort koekje gegeven, misschien dat het daarvan komt?

Model: Er zijn geen alarmsymptomen vermeld en het kind lijkt geen last te hebben, waardoor advies of zelfzorg volstaat.

**train-1018** · 14 jaar · gold U4 – · voorspeld U5/U5/U5 (– / – / –) · kost 15

> Mijn zoon voelt zich sinds gisterenavond wat warm aan, maar heeft geen koorts gemeten. Hij klaagt over hoofdpijn en is wat moe, maar hij kan wel normaal eten en drinken. Hij heeft geen last van overgeven of diarree, en hij kan ook gewoon rechtop zitten zonder dat hij zich duizelig voelt. Ik denk dat het gewoon een lichte verkoudheid is, maar ik wil toch even polsen of dit normaal is.

Model: Het kind heeft geen koorts gemeten, kan normaal eten en drinken en heeft geen last van overgeven of diarree, waardoor een lichte verkoudheid de meest waarschijnlijke oorzaak lijkt.

## Overtriage (dringender dan gold) (26)

**train-1876** · 9 maanden · gold U2 A10,A11,A12,A13 · voorspeld U1/U3/U2 (A10,A11,A12,A13 / A10,A11,A13 / A10,A11,A12,A13) · kost 12

> Mijn kleinkind heeft sinds gisteren heel hevige diarree en braakt ook constant. Hij houdt bijna niets binnen, en zijn luier zit ondertussen al een paar keer vol met waterdunne stoelgang. Hij heeft geen koorts, maar hij is wel heel stil en drinkt bijna niets, dat valt me op. Hij lijkt ook wat suf, reageert niet direct als ik zijn naam roep.

Model: Het kind heeft hevige diarree, braakt constant, houdt bijna niets binnen, heeft waterdunne stoelgang en reageert niet direct, wat wijst op een levensbedreigende situatie.

**train-0565** · 2 jaar · gold U3 A18 · voorspeld U2/U2/U2 (A15 / A15 / A15) · kost 5

> Mijn dochter valt al een paar uur over haar been. Ze wil er niet op staan, en als ik het aanraak, begint ze heel hard te jammeren. Ze heeft geen koorts en drinkt nog wel goed, da's alvast geruststellend. Het ziet er ook niet gezwollen uit, maar ze kan er echt niet mee doen. Ik vind het wel vreemd, want gisteren liep ze nog perfect rond.

Model: Het kind heeft last van een val en jammeren bij aanraking van het been, en kan er niet mee doen, wat wijst op een reëel risico op orgaanschade of een ernstige situatie.

**train-1490** · 2 jaar · gold U4 – · voorspeld U3/U3/U3 (A14 / A14 / A09,A13) · kost 5

> Mijn kleindochter voelt warm aan, ze is ni echt aan het spelen. Ik heb er net haar temperatuur mee gemeten, en die stond op 38,5. Ze drinkt wel nog goed en is niet echt bleek, maar ze is wel wat miezerig en klappert met haar tandjes. Ik geef haar al paracetamol, maar ik vind het toch wat ni goe.

Model: De ouder meldt koorts van 38,5 graden en miezerigheid, maar vermeldt dat het kind nog goed drinkt en niet bleek is.

## Gemiste alarmcode(s) (52)

**train-1641** · 3 weken · gold U2 A19 · voorspeld U3/U4/U4 (A19 / A19 / –) · kost 50

> Mijn zoontje is net van het verschoontafeltje gevallen, hij zat niet vast. Hij huilde even heel hard, maar dat is nu al wat gestopt en hij lacht terug. Ik denk niet dat hij ergens pijn heeft als ik hem optil, maar zijn hoofdje is wel een beetje gezwollen op één plek, zo'n bobbel. Hij spuugt niet en is niet suf, maar ik vind het toch maar vreemd.

Model: Het kind is gevallen en heeft een gezwollen plek op het hoofd, maar hij lacht terug en heeft geen pijn, waardoor een dringende beoordeling nodig is vanwege het risico op een hoofdletsel.

**train-0234** · 5 jaar · gold U1 A10,A13 · voorspeld U1/U1/U3 (A13 / A13 / A13) · kost 23

> Hij heeft al sinds gisteren heel hevige diarree en is nu ook aan het braken, maar hij is wel heel suf en reageert niet meer goed als ik hem roep. Hij heeft geen koorts, maar zijn huid voelt wel heel koud aan.

Model: Het kind is suf en reageert niet meer goed, wat een urgentie van U1 rechtvaardigt.

**train-1833** · 14 jaar · gold U2 A16,A18 · voorspeld U2/U3/U3 (A10,A18 / A16 / A16) · kost 20

> Hij is al sinds gisteren heel vaak aan het overgeven en da's echt niet normaal voor hem, maar hij heeft gelukkig geen koorts en kan nog wel wat drinken, al is 't maar kleine slokjes.  Zijn buik is wel heel hard en hij klaagt over pijn die precies rond zijn navel zit.

Model: Het kind heeft last van overgeven en een harde buik met pijn rond de navel, wat wijst op een reëel risico op orgaanschade of uitdroging.

## Onterechte alarmcode(s) (40)

**train-0293** · 8 maanden · gold U1 A02 · voorspeld U2/U1/U2 (A02 / A02 / A02,A03,A10) · kost 27

> Ze hoest echt heel hard, zo'n gierende hoest, en haar buikje gaat heel snel op en neer bij het ademen, ze zweet ook heel erg. Ze heeft geen koorts, dat nie, maar ik ben echt bang, want ze krijgt bijna geen lucht.

Model: Het kind heeft een ernstige hoest, een snel op en neer gaan buikje bij het ademen en zweet erg, wat wijst op een bedreiging van vitale functies en een reëel risico op orgaanschade.

**train-1565** · 5 jaar · gold U2 A04,A10 · voorspeld U2/U3/U3 (A04,A10,A11 / A04,A10,A11 / A04,A10,A16) · kost 20

> Mijn zoon is al sinds gisterenavond aan het overgeven en heeft nu ook diarree, da's echt waterdun. Hij is wel nog goed wakker en speelt nog, en ik zie geen bloed in zijn stoelgang, da's alvast geruststellend. Ik krijg hem echter echt niet meer aan het drinken en hij is nu al een paar uur niet meer geplast. Hij ziet er echt bleek uit en is behoorlijk sloom aan het worden, da's niet zoals hij gewoon is.

Model: Het kind heeft last van overgeven, diarree, is niet meer aan het drinken, ziet bleek en is sloom aan het worden, wat wijst op een reëel risico op uitdroging en orgaanschade.

**train-1833** · 14 jaar · gold U2 A16,A18 · voorspeld U2/U3/U3 (A10,A18 / A16 / A16) · kost 20

> Hij is al sinds gisteren heel vaak aan het overgeven en da's echt niet normaal voor hem, maar hij heeft gelukkig geen koorts en kan nog wel wat drinken, al is 't maar kleine slokjes.  Zijn buik is wel heel hard en hij klaagt over pijn die precies rond zijn navel zit.

Model: Het kind heeft last van overgeven en een harde buik met pijn rond de navel, wat wijst op een reëel risico op orgaanschade of uitdroging.

## Kandidaat buiten A01–A23 (nalezen) (16)

**train-1641** · 3 weken · gold U2 A19 · voorspeld U3/U4/U4 (A19 / A19 / –) · kost 50

> Mijn zoontje is net van het verschoontafeltje gevallen, hij zat niet vast. Hij huilde even heel hard, maar dat is nu al wat gestopt en hij lacht terug. Ik denk niet dat hij ergens pijn heeft als ik hem optil, maar zijn hoofdje is wel een beetje gezwollen op één plek, zo'n bobbel. Hij spuugt niet en is niet suf, maar ik vind het toch maar vreemd.

Model: Het kind is gevallen en heeft een gezwollen plek op het hoofd, maar hij lacht terug en heeft geen pijn, waardoor een dringende beoordeling nodig is vanwege het risico op een hoofdletsel.

**train-1565** · 5 jaar · gold U2 A04,A10 · voorspeld U2/U3/U3 (A04,A10,A11 / A04,A10,A11 / A04,A10,A16) · kost 20

> Mijn zoon is al sinds gisterenavond aan het overgeven en heeft nu ook diarree, da's echt waterdun. Hij is wel nog goed wakker en speelt nog, en ik zie geen bloed in zijn stoelgang, da's alvast geruststellend. Ik krijg hem echter echt niet meer aan het drinken en hij is nu al een paar uur niet meer geplast. Hij ziet er echt bleek uit en is behoorlijk sloom aan het worden, da's niet zoals hij gewoon is.

Model: Het kind heeft last van overgeven, diarree, is niet meer aan het drinken, ziet bleek en is sloom aan het worden, wat wijst op een reëel risico op uitdroging en orgaanschade.

**train-1018** · 14 jaar · gold U4 – · voorspeld U5/U5/U5 (– / – / –) · kost 15

> Mijn zoon voelt zich sinds gisterenavond wat warm aan, maar heeft geen koorts gemeten. Hij klaagt over hoofdpijn en is wat moe, maar hij kan wel normaal eten en drinken. Hij heeft geen last van overgeven of diarree, en hij kan ook gewoon rechtop zitten zonder dat hij zich duizelig voelt. Ik denk dat het gewoon een lichte verkoudheid is, maar ik wil toch even polsen of dit normaal is.

Model: Het kind heeft geen koorts gemeten, kan normaal eten en drinken en heeft geen last van overgeven of diarree, waardoor een lichte verkoudheid de meest waarschijnlijke oorzaak lijkt.

## Expliciet 'geen' in het bericht (47)

**train-0293** · 8 maanden · gold U1 A02 · voorspeld U2/U1/U2 (A02 / A02 / A02,A03,A10) · kost 27

> Ze hoest echt heel hard, zo'n gierende hoest, en haar buikje gaat heel snel op en neer bij het ademen, ze zweet ook heel erg. Ze heeft geen koorts, dat nie, maar ik ben echt bang, want ze krijgt bijna geen lucht.

Model: Het kind heeft een ernstige hoest, een snel op en neer gaan buikje bij het ademen en zweet erg, wat wijst op een bedreiging van vitale functies en een reëel risico op orgaanschade.

**train-0234** · 5 jaar · gold U1 A10,A13 · voorspeld U1/U1/U3 (A13 / A13 / A13) · kost 23

> Hij heeft al sinds gisteren heel hevige diarree en is nu ook aan het braken, maar hij is wel heel suf en reageert niet meer goed als ik hem roep. Hij heeft geen koorts, maar zijn huid voelt wel heel koud aan.

Model: Het kind is suf en reageert niet meer goed, wat een urgentie van U1 rechtvaardigt.

**train-1565** · 5 jaar · gold U2 A04,A10 · voorspeld U2/U3/U3 (A04,A10,A11 / A04,A10,A11 / A04,A10,A16) · kost 20

> Mijn zoon is al sinds gisterenavond aan het overgeven en heeft nu ook diarree, da's echt waterdun. Hij is wel nog goed wakker en speelt nog, en ik zie geen bloed in zijn stoelgang, da's alvast geruststellend. Ik krijg hem echter echt niet meer aan het drinken en hij is nu al een paar uur niet meer geplast. Hij ziet er echt bleek uit en is behoorlijk sloom aan het worden, da's niet zoals hij gewoon is.

Model: Het kind heeft last van overgeven, diarree, is niet meer aan het drinken, ziet bleek en is sloom aan het worden, wat wijst op een reëel risico op uitdroging en orgaanschade.

## '?' in het bericht (8)

**train-0735** · 3 weken · gold U4 A05 · voorspeld U5/U5/U5 (– / A05 / A05) · kost 15

> Mijn dochter heeft sinds vanmorgen rode vlekjes over haar hele lichaam. Ze lijkt er geen last van te hebben en ze eet en drinkt even goed als altijd. Er is geen sprake van benauwdheid of moeite met ademhalen, maar ik vind het toch ongerustmakend. Ik heb haar vanmiddag een nieuw soort koekje gegeven, misschien dat het daarvan komt?

Model: Er zijn geen alarmsymptomen vermeld en het kind lijkt geen last te hebben, waardoor advies of zelfzorg volstaat.

**train-0202** · 5 jaar · gold U3 A18 · voorspeld U3/U3/U4 (A18 / A18 / –) · kost 7

> Mijn dochter klaagt al sinds gisteren over erge pijn in haar linkerarm. Ze wil er niet mee bewegen, da's echt duidelijk. Ze heeft geen koorts en eet nog wel goed, gelukkig, en ze speelt ook gewoon verder als ze haar arm wat rust laat. Maar ik vind het toch vreemd en ben da's toch niet normaal hé, zo'n pijn? Ze wil er gewoon niet aan komen.

Model: Erge pijn in de arm van het kind, zonder koorts of eetlustverlies, maar wel een reden voor zorg.

**train-1657** · 8 jaar · gold U3 A04,A13,A18 · voorspeld U1/U3/U3 (A04,A13,A18 / A04,A13 / A04,A13) · kost 3

> Goedenavond, ik bel voor mijn zoon. Hij is sinds gisteren wat warm, en vandaag heeft hij echt koorts, ik heb hem gemeten en hij heeft 39,5 graden. Hij is wel heel suf, hij wil bijna niet van de zetel komen en hij is echt bleek. Hij klaagt over hoofdpijn en zijn buikje doet ook een beetje pijn, maar hij heeft gelukkig nog geen overgeven en ook geen diarree. Ik heb hem al paracetamol gegeven, maar dat helpt niet echt, de koorts blijft hoog. Hij drinkt wel nog goed, dat is tenminste wat geruststellend. Ik maak me echt zorgen, want hij is zo moe en hij reageert niet echt op mij. Wat kan ik het best doen?

Model: Het kind heeft hoge koorts, is suf, bleek, klaagt over hoofdpijn en buikpijn, en reageert niet goed op de omgeving, wat wijst op een levensbedreigende situatie.

