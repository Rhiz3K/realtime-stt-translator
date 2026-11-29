# Měření živých titulků na české řeči

Osm česky namluvených vět se přehraje v reálném čase přes stejný aplikační endpoint `/ws/audio`. Pro každou větu se porovnají Google, OpenAI se streamovaným HTTP a OpenAI s trvalým překladovým WebSocketem. Chromium zaznamená okamžik, kdy jsou anglický a ruský titulek společně v DOM při vykreslování. [Zadání #16](https://github.com/Rhiz3K/realtime-stt-translator/issues/16)

## Spuštění

Příkazy spouštějte z kořene repozitáře ve vývojovém prostředí aplikace. Prohlížeč může být systémový Google Chrome, Chromium stažené Playwrightem nebo spustitelný soubor určený proměnnou `BENCHMARK_CHROME_BIN`.

```bash
pip install -r requirements.txt -r requirements-dev.txt -r benchmarks/requirements.txt
python -m playwright install --only-shell chromium
pytest benchmarks/test_benchmark.py
python -m benchmarks.bench --smoke
```

Přepínač `--smoke` používá lokální náhrady poskytovatelů a syntetický zvuk. Ověřuje přehrávání, zobrazení obou jazyků a výpočet metrik. Pro živé měření stáhněte veřejné nahrávky a zpřístupněte procesům `GEMINI_API_KEY` a `OPENAI_API_KEY` přes prostředí. Následující běh použije placená API.

```bash
python -m benchmarks.bench --fetch
python -m benchmarks.bench --verify-only
python -m benchmarks.bench --repeats 2 --output-json /tmp/czech-caption-results.json
```

Při použití jiné složky přidejte stejný argument `--samples-dir` ke všem třem příkazům. `--clips` přijímá identifikátory vět z manifestu a `--configs` výběr z `google`, `openai_http` a `openai_ws`. Jeden průchod osmi větami obsahuje 57 sekund nahrávek před přidáním koncového ticha.

## Výsledky

- **Latence prvního páru** měří čas od odhadnutého začátku řeči do prvního zobrazeného páru, ve kterém oba jazyky splní referenční kritéria. **Latence finálního páru** se počítá od odhadnutého konce řeči. Výstup uvádí p50, p95 a počet úspěchů z celkového počtu pokusů. Pokud kritérium nesplní žádný pokus, příslušná latence zůstane prázdná.
- **Správnost** hodnotí předem určené významové prvky v EN a RU včetně čísel, jmen a záporů. Výsledky jsou uvedené pro každý jazyk i pro společný pár. Automatické hodnocení má omezený slovník přípustných formulací.
- **Čas jednotlivých kroků** zahrnuje otevření relace, první přepis od prvního rámce na serveru, čekání ve frontě a dobu překladu. Každá věta začíná v nové relaci. Do měření připojení se u OpenAI WebSocketu započte i přípravný požadavek. HTTP navazuje překladové spojení při první větě.
- **Spotřeba** uvádí dobu předaného PCM a hlášené překladové tokeny na minutu. JSON uchovává také počty pozorování a případnou délku nebo tokeny přepisu vrácené OpenAI. Výpočet skutečné ceny a spotřeby zrušených požadavků vyžaduje údaje poskytovatele.

Přehrávání nahrazuje hardwarový mikrofon a prochází skutečným uživatelským rozhraním. Hranice řeči jsou akustický odhad po 20ms oknech. Sada obsahuje krátké čtené věty od mužských mluvčích. Projevy ve více hlasech, hluk v místnosti a vstupní zpoždění mikrofonu vyžadují samostatné měření. V závěrečném reportu jsou měření a identifikátory veřejných ukázek. Obsah titulků se vyhodnotí v paměti.

## Nahrávky a licence

Ukázky pocházejí ze sady `google/fleurs`, rozdělení `cs_cz/test`, revize `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Manifest uvádí pro každý soubor kontrolní součet SHA-256, český přepis, referenční překlady a hodnoticí kritéria. Před živým během se ověřuje každý soubor. [Manifest](manifest.json) · [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [Conneau et al., FLEURS (2022)](https://arxiv.org/abs/2205.12446) · [Licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
