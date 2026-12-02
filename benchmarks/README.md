# Měření živých titulků na české řeči

Osm česky namluvených nahrávek se přehraje v reálném čase přes stejný aplikační endpoint `/ws/audio`. Pro každou nahrávku se porovnají Google, OpenAI se streamovaným HTTP a OpenAI s trvalým překladovým WebSocketem. Chromium ověří viditelnost, styl, ořez i zakrytí anglického a ruského textu na prvním snímku vykreslení a zaznamená čas v zanořeném `requestAnimationFrame` jako konzervativní horní mez. [Zadání #16](https://github.com/Rhiz3K/realtime-stt-translator/issues/16)

## Spuštění

Příkazy spouštějte z kořene repozitáře ve vývojovém prostředí aplikace. Prohlížeč může být systémový Google Chrome, Chromium stažené Playwrightem nebo spustitelný soubor určený proměnnou `BENCHMARK_CHROME_BIN`.

```bash
pip install -r requirements.txt -r requirements-dev.txt -r benchmarks/requirements.txt
python -m playwright install --only-shell chromium
pytest benchmarks/test_benchmark.py
python -m benchmarks.bench --smoke
```

Přepínač `--smoke` používá lokální náhrady poskytovatelů a syntetický zvuk. Ověřuje přehrávání, viditelné vykreslení obou jazyků a výpočet metrik. Pro živé měření stáhněte veřejné nahrávky a zpřístupněte procesům `GEMINI_API_KEY` a `OPENAI_API_KEY` přes prostředí. Následující běh použije placená API.

```bash
python -m benchmarks.bench --fetch
python -m benchmarks.bench --verify-only
python -m benchmarks.bench --repeats 2 --output-json /tmp/czech-caption-results.json
```

Při použití jiné složky přidejte stejný argument `--samples-dir` ke všem třem příkazům. `--clips` přijímá identifikátory nahrávek z manifestu a `--configs` výběr z `google`, `openai_http` a `openai_ws`. Jeden průchod osmi nahrávkami obsahuje přibližně 62 sekund zvuku před přidáním koncového ticha.

Pro kontrolu historie Googlu lze v jedné placené relaci přehrát ukázky `1945` a `1748`.
Příkaz vyžaduje `GEMINI_API_KEY` a stejné ověřené soubory. Výsledek `passed`
znamená, že každá věta měla vlastní finální přepis se svými referenčními slovy.
Výsledek `first_turn_repeated` označuje opakování obsahu první věty ve druhém
přepisu. Při nerozpoznaných referenčních slovech vypíše `inconclusive`.
[Význam finálních přepisů v režimu VERBATIM](https://aistudio.google.com/docs/live-api/live-transcribe#interim-transcriptions)

```bash
python -m benchmarks.google_turns --samples-dir /path/to/verified/fleurs
```

## Primární Web Speech v prohlížeči

Pro samostatné měření českého přepisu spusťte lokální aplikaci. Režim `benchmarks.smoke_server:app` může obsloužit překlad bez placeného API. Nativní službu Web Speech poskytuje prohlížeč. Pro každý klip otevřete novou relaci, klikněte na Start a sledujte české zprávy `interim` a `final` na `/ws/transcript`. Při pokusu o přechod na záložní `/ws/audio` tento socket zablokujte a zaznamenejte příčinu. Text potřebný pro hodnocení držte jen v paměti.

```bash
PYTHON_DOTENV_DISABLED=1 AUTH_ENABLED=false CAPTION_PROVIDER=openai \
  python -m uvicorn benchmarks.smoke_server:app --host 127.0.0.1 --port 8000
```

- **Google Chrome.** Z ověřeného WAV vytvořte mono PCM16 při 16 kHz pomocí `prepare_wav` z `benchmarks/bench.py`. Přidejte sekundu ticha před klip a dvě sekundy za něj. Spusťte desktopový Chrome s čerstvým profilem a přepínači `--use-fake-device-for-media-stream`, `--use-fake-ui-for-media-stream` a `--use-file-for-fake-audio-capture=/absolutni/cesta/klip.wav%noloop`. Aplikace dostane zvukový track ze souboru a předá jej nativnímu `SpeechRecognition.start(track)`.
- **Safari na macOS.** Připojte přehrávač WAV k virtuálnímu zvukovému vstupu a zvolte jej jako výchozí mikrofon systému i jako vstup pro Safari. Před povolením přístupu ověřte, že do něj jde jen zvuk přehrávače a že při pozastavení souboru ukazuje ticho. V Safari otevřete lokální aplikaci. Po Start přehrajte každý ověřený soubor jednou, vyčkejte na finální přepis nebo na chybu a poznamenejte verzi Safari, macOS a počet úspěšných klipů.

Při měření v Chromu jsme kontrolovali jazyk `cs-CZ`, skutečný začátek rozpoznávání a předání zvukového tracku. Ve druhém průchodu jsme energetický průběh zachycený v prohlížeči porovnali s veřejnou nahrávkou po 20 ms. Korelace byla 0,934 až 0,987. Z takto srovnaných hodin jsme určili čas od začátku řeči do první hypotézy a od konce řeči do finálního přepisu. Slovní chybovost zahrnuje záměny, vynechání a vložení slov. Při chybějícím finálním přepisu se započítají všechna slova reference jako vynechaná. [Výsledky měření v Chromu](results/2026-11-29-cs-web-speech.json)

## Výsledky

- **Latence prvního páru** měří čas od odhadnutého začátku řeči do prvního prokazatelně zobrazeného páru, ve kterém oba jazyky splní referenční kritéria. **Latence finálního páru** se počítá od odhadnutého konce řeči. Viditelnost obou jazyků (obsah, neprůhlednost, velikost písma, barva, ořez ve scrollovacích kontejnerech a zakrytí jinými prvky) se ověřuje v prvním snímku před vykreslením; čas zobrazení se zapisuje až v zanořeném `requestAnimationFrame` (konzervativní horní mez po vykreslení), aniž by byl pár viditelný v prvním snímku vyřazen kvůli nahrazení až v dalším snímku. Výstup uvádí p50, p95 a počet úspěchů z celkového počtu pokusů. Pokud kritérium nesplní žádný pokus, příslušná latence zůstane prázdná.
- **Správnost** hodnotí předem určené významové prvky v EN a RU včetně čísel, jmen a záporů. Výsledky jsou uvedené pro každý jazyk i pro společný pár. Automatické hodnocení má omezený slovník přípustných formulací.
- **Čas jednotlivých kroků** zahrnuje otevření relace, první přepis od prvního rámce na serveru, čekání ve frontě a dobu skutečných překladových volání (`translation_succeeded`). Počítadla volání (`ok/fail/cancel/retry`) zachycují jen skutečná volání poskytovatele; znovupoužité finální překlady (`final_reused`) jsou uvedené zvlášť bez syntetické nulové latence. Každá nahrávka začíná v nové relaci. Do měření připojení se u OpenAI WebSocketu započte i přípravný požadavek. HTTP navazuje překladové spojení při první větě.
- **Spotřeba** uvádí dobu předaného PCM a hlášené překladové tokeny na minutu výhradně za řádně uzavřené relace (`session_close`), takže neuzavřené nebo nezachycené relace nezkreslují poměr tokenů k délce zvuku a jsou v reportu vyčísleny zvlášť. U Gemini zahrnuje `output_tokens` také hlášené `thoughts_token_count`; chybějící metadata o spotřebě (`usage_metadata`, `cached_tokens`, `thoughts_token_count` nebo spotřeba Gemini Live STT) zůstávají označena jako neznámá (`n/a` / `null`), nikoli jako nula. JSON uchovává také počty pozorování a případnou délku nebo tokeny přepisu vrácené OpenAI. Výpočet skutečné ceny a spotřeby zrušených požadavků vyžaduje údaje poskytovatele.

Přehrávání nahrazuje hardwarový mikrofon a prochází skutečným uživatelským rozhraním. Hranice řeči jsou akustický odhad po 20ms oknech. Sada kombinuje šest mužských nahrávek střední délky (6,6–7,8 s) a dvě ženské nahrávky: krátkou promluvu (`819`, 4,32 s WAV, 2,60 s aktivní řeči `< 3 s`) a dlouhou dvouvětou nahrávku (`431`, 14,94 s `> 12 s`, 3 hranice segmentace v `AudioSegmenter`). Projevy ve více hlasech, hluk v místnosti a vstupní zpoždění mikrofonu vyžadují samostatné měření. V závěrečném reportu jsou měření a identifikátory veřejných ukázek. Obsah titulků se vyhodnotí v paměti.

## Nahrávky a licence

Ukázky pocházejí ze sady `google/fleurs`, konfigurace `cs_cz` (rozdělení `test` a `train`), revize `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Rozdělení `cs_cz/test` (723 nahrávek) a `cs_cz/dev` (305 nahrávek) obsahují výhradně mužské mluvčí a žádný soubor pod 3,0 s celkové délky; ani `cs_cz/train` (2 811 nahrávek, z toho 1 886 ženských) nemá soubor pod 3,0 s celkové délky WAV (nejkratší WAV má 3,36 s mužský / 3,48 s ženský), proto nahrávka `819` (`train`, ženský hlas) pokrývá krátkou aktivní řeč 2,60 s (`< 3 s`) a nahrávka `431` (`train`, ženský hlas) dlouhou 14,94s (`> 12 s`) segmentovanou řeč. Manifest uvádí pro každý soubor rozdělení, kontrolní součet SHA-256, český přepis, referenční překlady a hodnoticí kritéria. Před živým během se ověřuje každý soubor. [Manifest](manifest.json) · [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [Conneau et al., FLEURS (2022)](https://arxiv.org/abs/2205.12446) · [Licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
