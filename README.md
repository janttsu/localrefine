# LocalRefine

LocalRefine on terminaalityökalu (`localrefine`), jolla paikalliset kielimallit (Ollama) ehdottavat parannuksia omaan koodiin. Mallit arvioivat toistensa ehdotukset ristiin. Vain kynnyksen ylittävät ehdotukset näytetään. Hyväksytyistä diffeistä voi tehdä commitin omalle haaralle. Benchmark päivittää paremmuusjärjestyksen, ja seuraavilla kerroilla paremmin pärjänneet mallit saavat enemmän generointivuoroja.

Koodi lähtee vain siihen Ollama-osoitteeseen, joka on konfiguraatiossa. Oletus on tämä kone. Työkalussa ei ole telemetriaa eikä pilvipalvelua.

## Vaatimukset

- Python 3.11 tai uudempi
- [Ollama](https://ollama.com/) käynnissä
- Vähintään kaksi chat-mallia, jotta ristiinarviointi on aito. Yhdellä mallilla työkalu arvioi itseään ja laskee pisteestä 0.15.
- `git`, jos haluat commit-haaran. Ilman gitiä diffit voi silti kirjoittaa levylle.

## Asennus

```bash
cd ~/localrefine
python -m venv .venv
source .venv/bin/activate
pip install -e .
localrefine doctor
```

`doctor` kertoo, vastaako Ollama ja puuttuuko joku konfiguroitu malli.

## Mallien lataus

Oletuskonfiguraatio olettaa nämä tagit. Vaihda ne niihin, jotka `ollama list` näyttää.

```bash
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5-coder:14b
```

Kevyet mallit ovat listassa `models.light`, raskaat `models.heavy`. Upotusmallit (nimessä `embed`) ohitetaan.

Oletusosoite on `http://127.0.0.1:11434`. `OLLAMA_HOST` voittaa konfiguraatiotiedoston.

## Konfiguraatio

```bash
localrefine init
# kirjoittaa ~/.config/localrefine/config.toml
```

Sama pohja on tiedostossa `config.example.toml`. Projektikohtainen tiedosto `./localrefine.toml` voittaa kotihakemiston tiedoston. Latausjärjestys:

1. sisäänrakennetut oletukset
2. `~/.config/localrefine/config.toml`
3. `./localrefine.toml`
4. `$LOCALREFINE_CONFIG`
5. `$OLLAMA_HOST` (myös `.env`)

`num_ctx = 0` tarkoittaa, että kontekstia ei lähetetä. Monella tagilla konteksti on leivottu malliin, ja liian suuri arvo voi ajaa pienen näytönohjaimen muistin yli.

## Käyttöliittymä

```bash
localrefine
```

1. Valitse projekti listasta tai kirjoita polku. Lista etsii oletuksena nimet `example-app`, `demo-service` ja `test-project` kotihakemistosta, kahden tason syvyydeltä. Nimet voi vaihtaa konfiguraatiossa.
2. Valitse tehtävä tai kirjoita oma. Valmiit tehtävät: bugit, tietoturva, yksinkertaistaminen, ulkoasu, dokumentaatio, refaktorointi.
3. Ajo näyttää, mitä mallia kutsutaan. Keskeytys vaikuttaa vasta meneillään olevan kutsun jälkeen.
4. Ehdotuslistassa näkyvät kynnyksen ylittävät diffit. Avaa rivi, hyväksy (`a`), hylkää (`x`) tai muokkaa patchia (`e`).
5. `Commit` (`c`) luo haaran `localrefine/<aika>-<tehtävä>` ja commitoi vain hyväksytyt tiedostot. Pushia ei tehdä.

Tiedosto, jossa on omia tallentamattomia muutoksia, jätetään rauhaan.

Kokeile ilman omaa projektia:

```bash
localrefine
# poluksi examples/example-app, tehtäväksi "etsi bugit ja paranna tietoturvaa"
```

## Komentorivi

```bash
localrefine doctor
localrefine models
localrefine rankings

localrefine run \
  --project examples/example-app \
  --task "etsi bugit ja paranna tietoturvaa"

localrefine run \
  --project ~/src/demo-service \
  --task "yksinkertaista koodia" \
  --models qwen2.5-coder:7b qwen2.5-coder:14b \
  --apply

localrefine run --project . --task "lisää dokumentaatiota" --apply --commit

localrefine bench
localrefine bench --models qwen2.5-coder:7b qwen2.5-coder:14b
localrefine show --project examples/example-app
```

`--json` tulostaa ehdotukset ja pisteet koneellisesti. Edistyminen menee stderr-virtaan.

`--apply` kirjoittaa levylle vain kynnyksen ylittävät ehdotukset. `--commit` vaatii `--apply`. `--show-all` näyttää myös heikot, mutta ei hyväksy niitä.

Poistumiskoodit: `0` kun vähintään yksi ehdotus ylitti kynnyksen, `1` kun kaikki jäivät alle, `2` kun Ollama, polku tai konfiguraatio on rikki.

## Miten ajo etenee

1. Kansio luetaan. Ohitetaan `.git`, `node_modules`, `venv`, `.venv`, `__pycache__`, `dist`, `build` ja vastaavat. Binäärit ja yli 1,5 Mt tiedostot ohitetaan. Prompttiin otetaan tehtävään osuvimmat tiedostot tavubudjetin sisällä.
2. Valitut mallit tuottavat unified diffejä JSON-muodossa. Jos malli palauttaa koko tiedoston, siitä tehdään diff.
3. Jokainen ehdotus arvioidaan toisella mallilla. Arvioija ei ole ehdotuksen tekijä, jos toinen malli on mukana.
4. Piste on neljän arvosanan painotettu keskiarvo, jaettuna kymmenellä:

   `0.35 * oikeellisuus + 0.25 * turvallisuus + 0.25 * hyödyllisyys + 0.15 * selkeys`

   Jokainen arvosana on 0–10. Jos turvallisuus on 3 tai alle, kokonaispiste katkaistaan 0.40:een. Oletuskynnys on 0.65, joten turvaton ehdotus ei tule listaan.
5. Itsearviosta vähennetään 0.15.
6. Kynnyksen ylittävät näytetään. Loput jäävät talteen ja saa näkyviin napista "Näytä kaikki".

## Benchmark ja paremmuusjärjestys

```bash
localrefine bench
```

Ajaa neljä pientä tehtävää (keskiarvon bugi, SQL-injektio, haarautumisen yksinkertaistus, docstring) jokaisella valitulla mallilla. Tehtävät ovat työkalun mukana, eivätkä ne lue omia projektejasi. Sen jälkeen mallit arvioivat toistensa vastaukset, ja tulos tallennetaan SQLite-kantaan `~/.local/share/localrefine/localrefine.sqlite`.

Sama kanta päivittyy myös tavallisista ajoista. Mallin liukuva keskiarvo:

- ensimmäinen mitattu pistemäärä korvaa priorin 0.55
- sen jälkeen `uusi = vanha * 0.65 + näyte * 0.35`

Jokaisesta mallikutsusta tallennetaan odotusaika ja nopeus. Nopeus on Ollaman ilmoittama tuotantotahti (eval-tokenia sekunnissa). Odotusaika on seinäkello, joten jonotus lasketaan kustannukseksi.

`laatu/min` on laadun liukuva keskiarvo jaettuna keskimääräisellä generointiajalla, kerrottuna 60:llä. Korkea luku tarkoittaa, että malli tuottaa hyvän ehdotuksen nopeasti. `localrefine rankings` ja TUI:n Tulokset-näkymä listaavat mallit tämän mukaan ja näyttävät trendin vanhimmasta näytteestä uusimpaan. Sama näkymä näyttää myös jokaisen ajon laadun, generointisekunnit ja laatu/min erikseen, jotta hyötyä ja aikaa voi verrata ajon ajon jälkeen.

Automaattivalinta:

- paras malli on aina mukana
- malleja otetaan vähintään kaksi, jos ne on asennettu, jotta ristiinarviointi onnistuu
- todennäköisyydellä `explore_rate` (oletus 0.35) yksi paikka annetaan vähän nähdylle mallille
- muut paikat arvotaan painolla `keskiarvo²`

Malli, joka ei palauta jäsennettävää ehdotusta, saa luotettavuuspisteen 0.15. Aikakatkaisu ei laske pisteitä, se keskeyttää ajon.

`localrefine rankings` näyttää järjestyksen. TUI:n Benchmark-näkymä näyttää saman taulun ja viimeisimmän ajon rivit.

## Tietosuoja

Pyynnöt tehdään suoralla HTTP-yhteydellä ilman ympäristön HTTP-proxyä, jotta `HTTP_PROXY` ei vie koodia muualle. Jos `base_url` ei ole localhost, `localrefine doctor` varoittaa: silloin koodi lähtee tuohon osoitteeseen.

Promptissa tiedostot on rajattu dataksi. Malli ohjeistetaan olemaan noudattamatta koodiin kirjoitettuja käskyjä.

## Rakenne

```
localrefine/
  main.py        käynnistys, TUI ja CLI
  config.py      config.toml ja .env
  ollama.py      paikallinen Ollama-asiakas
  analyzer.py    projektin luku ja ehdotusten pyyntö
  validator.py   ristiinarviointi ja pisteytys
  benchmark.py   vakiotehtävät
  pipeline.py    yhteinen ajo TUI:lle ja CLI:lle
  store.py       SQLite ja mallivalinta
  patches.py     diff, hyväksyntä, commit
  ui.py          Textual-näkymät
examples/example-app
tests/
```

## Testit

```bash
pip install -e .
python -m unittest discover -s tests
```

Testit eivät kutsu Ollamaa. Ne käyttävät scriptattua asiakasta.

## Vianetsintä

| Oire | Mitä tehdä |
| --- | --- |
| `Ollama ei vastaa` | Käynnistä `ollama serve`. Tarkista portti `doctor`-tulosteesta. |
| `mallia ei ole asennettu` | `ollama pull <tagi>` tai vaihda tagi configiin. |
| Tyhjä vastaus | Pidä `think = false` tai kasvata `num_predict`. |
| Ei ehdotuksia listassa | Laske `run.min_score` tai paina "Näytä kaikki". Heikot jäivät kynnyksen alle. |
| Diff ei sovi | Malli tuotti väärän kontekstin. Muokkaa patchia näkymässä tai hylkää se. |
| Commit kieltäytyy | Tiedostossa oli omia muutoksia, tai kansio ei ole git-repositorio. |
| Hidas ajo | Raskas malli ja ristiinarviointi tekevät useita kutsuja. Rajaa `--models`. |
