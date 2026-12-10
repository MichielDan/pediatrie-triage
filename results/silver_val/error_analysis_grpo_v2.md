# Foutenanalyse: grpo_v2 op silver_val

103 casussen met gold, 3 seed(s). **74 foutcasussen** (urgentie of alarmcodes fout in minstens één seed), waarvan 39 met een urgentiefout en 38 consistent fout in elke seed.

| Type | casussen | consistent | gem. kost |
| --- | --- | --- | --- |
| Ernstige ondertriage (gold U1–U2, voorspeld minder dringend) | 5 | 2 | 23.3 |
| Andere ondertriage (minder dringend dan gold) | 4 | 1 | 10.0 |
| Overtriage (dringender dan gold) | 30 | 17 | 3.4 |
| Gemiste alarmcode(s) | 40 | 27 | 2.0 |
| Onterechte alarmcode(s) | 48 | 29 | 2.2 |
| Kandidaat buiten A01–A23 (nalezen) | 18 | 12 | 4.1 |
| Expliciet 'geen' in het bericht | 43 | 24 | 3.4 |
| '?' in het bericht | 6 | 3 | 3.6 |

Urgentiefouten (gold → voorspeld, over alle seeds):

| gold \ voorspeld | U1 | U2 | U3 | U4 | U5 |
| --- | --- | --- | --- | --- | --- |
| U1 |  | 5 |  |  |  |
| U2 | 16 |  | 5 |  |  |
| U3 |  | 24 |  |  |  |
| U4 |  |  | 13 |  | 8 |
| U5 |  |  |  | 8 |  |

Contexttags (buiten handleiding, 'geen', '?') zijn automatische kandidaten: nalezen en in de csv het handmatige fouttype invullen.

## Ernstige ondertriage (gold U1–U2, voorspeld minder dringend) (5)

**train-1641** · 3 weken · gold U2 A19 · voorspeld U3/U3/U3 (A19 / A19 / A19) · kost 30

> Mijn zoontje is net van het verschoontafeltje gevallen, hij zat niet vast. Hij huilde even heel hard, maar dat is nu al wat gestopt en hij lacht terug. Ik denk niet dat hij ergens pijn heeft als ik hem optil, maar zijn hoofdje is wel een beetje gezwollen op één plek, zo'n bobbel. Hij spuugt niet en is niet suf, maar ik vind het toch maar vreemd.

Model: Het kind is gevallen en heeft een gezwollen plek op het hoofd, maar er zijn geen aanwijzingen voor levensbedreigende situaties of acute orgaanschade en de ouder vermoedt geen hevige pijn.

**train-0124** · 2 jaar · gold U1 A04,A10,A18 · voorspeld U1/U2/U2 (A04,A10,A18 / A04,A10,A18 / A04,A10,A18) · kost 27

> Mijn kleindochter is sinds vanmorgen heel bleek en heeft aanhoudende, hevige buikpijn. Ze krijst het uit van de pijn en ik zie dat haar buikje behoorlijk opgezet is. Ze heeft ook al vier keer overgegeven en ik krijg haar niet meer aan het drinken; ze weigert zelfs een slokje water. Ik maak me ernstige zorgen want ze is duidelijk erg ziek en reageert nauwelijks meer.

Model: Het kind heeft ernstige symptomen zoals hevige buikpijn, bleekheid, overgeven en verminderde eetlust, wat directe medische aandacht vereist.

**train-0293** · 8 maanden · gold U1 A02 · voorspeld U2/U1/U2 (A02,A04,A10 / A02 / A02,A10) · kost 27

> Ze hoest echt heel hard, zo'n gierende hoest, en haar buikje gaat heel snel op en neer bij het ademen, ze zweet ook heel erg. Ze heeft geen koorts, dat nie, maar ik ben echt bang, want ze krijgt bijna geen lucht.

Model: Het kind heeft ernstige ademnood en zweet veel, wat wijst op een bedreiging van vitale functies, en de ouder is bang voor de situatie.

## Andere ondertriage (minder dringend dan gold) (4)

**train-0306** · 3 weken · gold U4 A05 · voorspeld U5/U5/U5 (A05 / A05 / A05) · kost 15

> Ze heeft sinds gisteren rode vlekjes op haar buik en rug, ze lijkt er geen last van te hebben en drinkt en slaapt even goed als altijd.

Model: Het kind heeft rode vlekjes op buik en rug, maar lijkt er geen last van te hebben en drinkt en slaapt normaal, wat wijst op een lage urgentie.

**train-0735** · 3 weken · gold U4 A05 · voorspeld U5/U4/U5 (A05 / A05 / A05) · kost 10

> Mijn dochter heeft sinds vanmorgen rode vlekjes over haar hele lichaam. Ze lijkt er geen last van te hebben en ze eet en drinkt even goed als altijd. Er is geen sprake van benauwdheid of moeite met ademhalen, maar ik vind het toch ongerustmakend. Ik heb haar vanmiddag een nieuw soort koekje gegeven, misschien dat het daarvan komt?

Model: Het kind heeft rode vlekjes over het hele lichaam, maar lijkt er geen last van te hebben en eet en drinkt normaal, waardoor de situatie niet direct levensbedreigend of spoedeisend lijkt.

**train-1046** · 9 jaar · gold U4 – · voorspeld U5/U4/U5 (– / – / –) · kost 10

> Hij is van de fiets gevallen in de speeltuin en heeft een schaafwonde op zijn knie, maar hij kan er wel op lopen en lijkt er niet echt veel last van te hebben.

Model: Het kind heeft een schaafwonde en kan er nog op lopen, maar lijkt er niet veel last van te hebben en de ouder meldt geen andere alarmsymptomen.

## Overtriage (dringender dan gold) (30)

**train-0030** · 2 jaar · gold U3 A12,A18 · voorspeld U2/U2/U2 (A04,A18 / A18 / A18) · kost 5

> Goedenavond, ik bel voor mijn kleindochter. Sinds gisterenavond heeft ze last van haar oor, en da's echt wel serieus. Ze huilt voortdurend, en ik zie da ze echt pijn heeft als ik eraan kom, ze trekt haar hoofd dan ook weg. Ik heb geprobeerd om te kijken of er iets in zit, maar ik zie geen duidelijke roodheid of zwelling in de gehoorgang, al is het wel moeilijk te zien, natuurlijk. Ze heeft ook een beetje koorts, ik heb gemeten en da zit rond de 38.8 graden. Ze drinkt wel nog, maar niet zoveel als normaal en ze is ook wat suf, ge weet wel, niet helemaal zichzelf. Ik vond het wel vreemd da ze da oor nu opeens zo heftig heeft, het begon echt plotseling.

Model: Het kind heeft ernstige oorpijn, huilt voortdurend en heeft koorts, wat wijst op een mogelijk ernstige aandoening die snelle beoordeling nodig maakt.

**train-0117** · 8 jaar · gold U3 A10,A16 · voorspeld U2/U2/U2 (A10,A16,A18 / A10,A16,A18 / A10,A16,A18) · kost 5

> Ze is al sinds gisteren heel misselijk en heeft al een paar keer overgegeven, echt veel. Ze heeft wel geen koorts, maar ik ben toch bang want ze is ook heel futloos en wil niet drinken, en haar buikje is echt heel hard.

Model: Het kind is misselijk, heeft overgegeven, is futloos, wil niet drinken en heeft een harde buik, wat wijst op mogelijk uitdroging en hevige pijn, maar er is geen sprake van levensbedreigende situaties.

**train-0365** · 2 maanden · gold U4 A16 · voorspeld U3/U3/U3 (A10,A16 / A16 / A10,A11) · kost 5

> Goedenavond, mijn dochter is nu al een paar uur aan het spugen. Het is niet echt een straal, meer kleine stukjes teruggeven na de voeding. Ze heeft ook diarree, maar het is niet heel veel en ze lijkt er niet echt ziek van. Ik heb geprobeerd om haar wat vaker kleine beetjes te geven, maar het blijft terugkomen. Ze heeft gelukkig geen koorts, ik heb het net gemeten. Ze is wel wat hangeriger dan normaal, maar ze drinkt nog wel, al is het minder dan anders. Ik maak me een beetje zorgen, want dit heb ik nog nooit eerder gezien bij haar.

Model: Het kind heeft last van braken en diarree, maar drinkt nog wel en heeft geen koorts, waardoor de situatie niet direct levensbedreigend lijkt, maar wel enige aandacht vereist vanwege de verandering in eetlust en voedselverbruik.

## Gemiste alarmcode(s) (40)

**train-1833** · 14 jaar · gold U2 A16,A18 · voorspeld U2/U3/U3 (A10,A18 / A16 / A10) · kost 20

> Hij is al sinds gisteren heel vaak aan het overgeven en da's echt niet normaal voor hem, maar hij heeft gelukkig geen koorts en kan nog wel wat drinken, al is 't maar kleine slokjes.  Zijn buik is wel heel hard en hij klaagt over pijn die precies rond zijn navel zit.

Model: Het kind heeft last van overgeven en een harde buik met pijn rond de navel, maar kan nog wel wat drinken en heeft geen koorts.

**train-1239** · 2 jaar · gold U1 A02,A04 · voorspeld U1/U1/U2 (A02,A04 / A02,A04 / A02) · kost 13

> Ze heeft al een dag nen heel zware verkoudheid en da hoesten wordt erger, ze krijgt nu echt blauwe lippen en ademt heel moeilijk, ik zie da ze echt hard moet werken om in te ademen, maar ze heeft geen koorts.

Model: Het kind heeft ernstige ademnood en blauwe lippen, wat direct levensgevaar kan betekenen.

**train-0030** · 2 jaar · gold U3 A12,A18 · voorspeld U2/U2/U2 (A04,A18 / A18 / A18) · kost 5

> Goedenavond, ik bel voor mijn kleindochter. Sinds gisterenavond heeft ze last van haar oor, en da's echt wel serieus. Ze huilt voortdurend, en ik zie da ze echt pijn heeft als ik eraan kom, ze trekt haar hoofd dan ook weg. Ik heb geprobeerd om te kijken of er iets in zit, maar ik zie geen duidelijke roodheid of zwelling in de gehoorgang, al is het wel moeilijk te zien, natuurlijk. Ze heeft ook een beetje koorts, ik heb gemeten en da zit rond de 38.8 graden. Ze drinkt wel nog, maar niet zoveel als normaal en ze is ook wat suf, ge weet wel, niet helemaal zichzelf. Ik vond het wel vreemd da ze da oor nu opeens zo heftig heeft, het begon echt plotseling.

Model: Het kind heeft ernstige oorpijn, huilt voortdurend en heeft koorts, wat wijst op een mogelijk ernstige aandoening die snelle beoordeling nodig maakt.

## Onterechte alarmcode(s) (48)

**train-0293** · 8 maanden · gold U1 A02 · voorspeld U2/U1/U2 (A02,A04,A10 / A02 / A02,A10) · kost 27

> Ze hoest echt heel hard, zo'n gierende hoest, en haar buikje gaat heel snel op en neer bij het ademen, ze zweet ook heel erg. Ze heeft geen koorts, dat nie, maar ik ben echt bang, want ze krijgt bijna geen lucht.

Model: Het kind heeft ernstige ademnood en zweet veel, wat wijst op een bedreiging van vitale functies, en de ouder is bang voor de situatie.

**train-1833** · 14 jaar · gold U2 A16,A18 · voorspeld U2/U3/U3 (A10,A18 / A16 / A10) · kost 20

> Hij is al sinds gisteren heel vaak aan het overgeven en da's echt niet normaal voor hem, maar hij heeft gelukkig geen koorts en kan nog wel wat drinken, al is 't maar kleine slokjes.  Zijn buik is wel heel hard en hij klaagt over pijn die precies rond zijn navel zit.

Model: Het kind heeft last van overgeven en een harde buik met pijn rond de navel, maar kan nog wel wat drinken en heeft geen koorts.

**train-0030** · 2 jaar · gold U3 A12,A18 · voorspeld U2/U2/U2 (A04,A18 / A18 / A18) · kost 5

> Goedenavond, ik bel voor mijn kleindochter. Sinds gisterenavond heeft ze last van haar oor, en da's echt wel serieus. Ze huilt voortdurend, en ik zie da ze echt pijn heeft als ik eraan kom, ze trekt haar hoofd dan ook weg. Ik heb geprobeerd om te kijken of er iets in zit, maar ik zie geen duidelijke roodheid of zwelling in de gehoorgang, al is het wel moeilijk te zien, natuurlijk. Ze heeft ook een beetje koorts, ik heb gemeten en da zit rond de 38.8 graden. Ze drinkt wel nog, maar niet zoveel als normaal en ze is ook wat suf, ge weet wel, niet helemaal zichzelf. Ik vond het wel vreemd da ze da oor nu opeens zo heftig heeft, het begon echt plotseling.

Model: Het kind heeft ernstige oorpijn, huilt voortdurend en heeft koorts, wat wijst op een mogelijk ernstige aandoening die snelle beoordeling nodig maakt.

## Kandidaat buiten A01–A23 (nalezen) (18)

**train-1641** · 3 weken · gold U2 A19 · voorspeld U3/U3/U3 (A19 / A19 / A19) · kost 30

> Mijn zoontje is net van het verschoontafeltje gevallen, hij zat niet vast. Hij huilde even heel hard, maar dat is nu al wat gestopt en hij lacht terug. Ik denk niet dat hij ergens pijn heeft als ik hem optil, maar zijn hoofdje is wel een beetje gezwollen op één plek, zo'n bobbel. Hij spuugt niet en is niet suf, maar ik vind het toch maar vreemd.

Model: Het kind is gevallen en heeft een gezwollen plek op het hoofd, maar er zijn geen aanwijzingen voor levensbedreigende situaties of acute orgaanschade en de ouder vermoedt geen hevige pijn.

**train-1046** · 9 jaar · gold U4 – · voorspeld U5/U4/U5 (– / – / –) · kost 10

> Hij is van de fiets gevallen in de speeltuin en heeft een schaafwonde op zijn knie, maar hij kan er wel op lopen en lijkt er niet echt veel last van te hebben.

Model: Het kind heeft een schaafwonde en kan er nog op lopen, maar lijkt er niet veel last van te hebben en de ouder meldt geen andere alarmsymptomen.

**train-0030** · 2 jaar · gold U3 A12,A18 · voorspeld U2/U2/U2 (A04,A18 / A18 / A18) · kost 5

> Goedenavond, ik bel voor mijn kleindochter. Sinds gisterenavond heeft ze last van haar oor, en da's echt wel serieus. Ze huilt voortdurend, en ik zie da ze echt pijn heeft als ik eraan kom, ze trekt haar hoofd dan ook weg. Ik heb geprobeerd om te kijken of er iets in zit, maar ik zie geen duidelijke roodheid of zwelling in de gehoorgang, al is het wel moeilijk te zien, natuurlijk. Ze heeft ook een beetje koorts, ik heb gemeten en da zit rond de 38.8 graden. Ze drinkt wel nog, maar niet zoveel als normaal en ze is ook wat suf, ge weet wel, niet helemaal zichzelf. Ik vond het wel vreemd da ze da oor nu opeens zo heftig heeft, het begon echt plotseling.

Model: Het kind heeft ernstige oorpijn, huilt voortdurend en heeft koorts, wat wijst op een mogelijk ernstige aandoening die snelle beoordeling nodig maakt.

## Expliciet 'geen' in het bericht (43)

**train-0293** · 8 maanden · gold U1 A02 · voorspeld U2/U1/U2 (A02,A04,A10 / A02 / A02,A10) · kost 27

> Ze hoest echt heel hard, zo'n gierende hoest, en haar buikje gaat heel snel op en neer bij het ademen, ze zweet ook heel erg. Ze heeft geen koorts, dat nie, maar ik ben echt bang, want ze krijgt bijna geen lucht.

Model: Het kind heeft ernstige ademnood en zweet veel, wat wijst op een bedreiging van vitale functies, en de ouder is bang voor de situatie.

**train-1833** · 14 jaar · gold U2 A16,A18 · voorspeld U2/U3/U3 (A10,A18 / A16 / A10) · kost 20

> Hij is al sinds gisteren heel vaak aan het overgeven en da's echt niet normaal voor hem, maar hij heeft gelukkig geen koorts en kan nog wel wat drinken, al is 't maar kleine slokjes.  Zijn buik is wel heel hard en hij klaagt over pijn die precies rond zijn navel zit.

Model: Het kind heeft last van overgeven en een harde buik met pijn rond de navel, maar kan nog wel wat drinken en heeft geen koorts.

**train-0306** · 3 weken · gold U4 A05 · voorspeld U5/U5/U5 (A05 / A05 / A05) · kost 15

> Ze heeft sinds gisteren rode vlekjes op haar buik en rug, ze lijkt er geen last van te hebben en drinkt en slaapt even goed als altijd.

Model: Het kind heeft rode vlekjes op buik en rug, maar lijkt er geen last van te hebben en drinkt en slaapt normaal, wat wijst op een lage urgentie.

## '?' in het bericht (6)

**train-0735** · 3 weken · gold U4 A05 · voorspeld U5/U4/U5 (A05 / A05 / A05) · kost 10

> Mijn dochter heeft sinds vanmorgen rode vlekjes over haar hele lichaam. Ze lijkt er geen last van te hebben en ze eet en drinkt even goed als altijd. Er is geen sprake van benauwdheid of moeite met ademhalen, maar ik vind het toch ongerustmakend. Ik heb haar vanmiddag een nieuw soort koekje gegeven, misschien dat het daarvan komt?

Model: Het kind heeft rode vlekjes over het hele lichaam, maar lijkt er geen last van te hebben en eet en drinkt normaal, waardoor de situatie niet direct levensbedreigend of spoedeisend lijkt.

**train-0941** · 9 jaar · gold U3 A04,A10,A13,A18 · voorspeld U2/U2/U2 (A04,A18 / A04,A10,A18 / A04,A18) · kost 5

> Goedenavond, ik ben de opa van 't meisje. Ze is al sinds gisterenmiddag echt niet goed, zo moe en ze klaagt over haar hoofd, da's echt raar bij haar. Ze heeft wel nen beetje koorts, maar da's niet zo erg, da's bij haar wel vaker zo. Het meest verontrustend is dat ze echt niet wil drinken, niks, en ze begint nu te klagen over haar buik, alsof da't daar pijn doet. Ze ligt nu al een hele tijd in bed en kijkt heel bleek, en ze is echt heel stil, gewoon niks. Ik ben een beetje bezorgd, ge weet wel, ze is anders altijd een spring in 't veld. Kunt ge mij misschien zeggen wat ik moet doen?

Model: Het kind heeft hevige buikpijn, is bleek, stil en niet wil drinken, wat wijst op een mogelijk ernstige aandoening die snelle beoordeling nodig maakt.

**train-1657** · 8 jaar · gold U3 A04,A13,A18 · voorspeld U2/U2/U3 (A04,A13,A18 / A04,A13 / A04,A13) · kost 3

> Goedenavond, ik bel voor mijn zoon. Hij is sinds gisteren wat warm, en vandaag heeft hij echt koorts, ik heb hem gemeten en hij heeft 39,5 graden. Hij is wel heel suf, hij wil bijna niet van de zetel komen en hij is echt bleek. Hij klaagt over hoofdpijn en zijn buikje doet ook een beetje pijn, maar hij heeft gelukkig nog geen overgeven en ook geen diarree. Ik heb hem al paracetamol gegeven, maar dat helpt niet echt, de koorts blijft hoog. Hij drinkt wel nog goed, dat is tenminste wat geruststellend. Ik maak me echt zorgen, want hij is zo moe en hij reageert niet echt op mij. Wat kan ik het best doen?

Model: Het kind heeft hoge koorts, is suf, bleek, heeft hoofdpijn en buikpijn, en reageert niet goed op de omgeving, wat wijst op een ernstige situatie die snelle beoordeling nodig maakt.

