# Revize českých živých titulků

Claude Fable 5.2 Max a Gemini 4 Neon xhigh přes Antigravity nezávisle posoudili verzi `916bd5f` z 29. listopadu 2026. Pro volbu modelů měli k dispozici výsledky živých běhů na českých nahrávkách FLEURS. Chování při poruchách jsme ověřili na skutečných aplikačních endpointech a klientském JavaScriptu se simulovanými poskytovateli. [Posuzovaná verze](https://github.com/Rhiz3K/realtime-stt-translator/tree/916bd5fb8231b2c0002c4f4a4fa5f31733a90aca)

## Nálezy na verzi `916bd5f`

### Vysoká · Mikrofon hlásí poslech, i když se zvuk už nepřepisuje

Když OpenAI ohlásil chybu přepisu první věty a druhá ještě čekala na výsledek, server přestal předávat zvuk. Prohlížeč ukazoval „Poslouchám…“ dalších pět sekund. Dva bloky odeslané v této době k přepisu nedorazily. Stejně dopadl test s překladem přes HTTP i přes WebSocket. [Obsluha chyby přepisu na posuzované verzi](https://github.com/Rhiz3K/realtime-stt-translator/blob/916bd5fb8231b2c0002c4f4a4fa5f31733a90aca/app/main.py#L1005)

### Vysoká · Při výpadku překladového WebSocketu z historie vypadnou potvrzené věty

Na `/ws/transcript` i `/ws/audio` přijal server čtyři potvrzené věty. Když při druhém překladu vypadl WebSocket služby OpenAI Responses, v historii zůstal jen první překlad. Stavová hláška oznámila chybu. U zbývajících tří vět chyběl záznam. [Překladová fronta na posuzované verzi](https://github.com/Rhiz3K/realtime-stt-translator/blob/916bd5fb8231b2c0002c4f4a4fa5f31733a90aca/app/google_audio.py#L693)

### Střední · Stop při použití Web Speech může uložit odvolaný náhled

Web Speech po stisku Stop odvolal rozepsaný náhled. Když včas nepřišla událost `end`, klient zapsal jeho překlad do historie jako nepotvrzený. V dalším testu byla poslední věta dokončená, ale událost `no-speech` před `end` vyvolala falešné varování. Klient by měl během zastavování dál přijímat odvolání náhledu a při tichu vyhodnotit zbývající text a stav mikrofonu v události `end`. [Události rozpoznávače](../../app/static/web-speech.js#L86)

### Nižší · Server při odpojení zbytečně čeká na druhý zápis

Když server nedokázal doručit prohlížeči `interim_reset`, pokusil se po stejném spojení odeslat ještě `session_failed`. S testovací lhůtou 60 ms trvalo ukončení na obou endpointech přibližně 125 ms. Při výjimce `WebSocketDisconnect` by měl server zrušit rozpracovanou placenou práci a uvolnit relaci. [Textový endpoint](../../app/main.py#L1293) · [Zvukový endpoint](../../app/main.py#L1105)

## Opravy po revizi

U obou nálezů s vysokou prioritou máme regresní test. Při selhání první věty dostane prohlížeč `openai_unavailable` ještě před dokončením už přijatého audia. Test poté doručí přepis druhé věty a ověří, že se její překlad zobrazil.

Při trvalé ztrátě překladového spojení oba endpointy doručí první přeloženou větu a jednotlivě označí každou ze tří zbývajících včetně opakovaného textu. Testy pokrývají výpadek během poslechu i po Stop, zachování hotového překladu stejného náhledu a počet požadavků na poskytovatele. Klientský test ověřuje počet značek i zachování původní příčiny u mikrofonu. [Testy OpenAI](../../tests/test_openai.py) · [Test klientského rozhraní](../../tests/frontend-runtime.test.cjs)

Po Stop zpracuje klient odvolání náhledu ihned, i když server nevrátí potvrzení. Při `no-speech` vyčká na konec rozpoznávání nebo na časový limit. Regresní testy pokrývají dokončenou větu i dosud nepotvrzený závěr. [Testy Stop ve Web Speech](../../tests/frontend-runtime.test.cjs)

Při selhání zápisu do prohlížeče se na obou endpointech zruší rozpracované překlady a uvolní slot. Testy ověřují jediný pokus o zápis i při souběhu s čekajícím odesíláním audia po Stop. [Testy odpojení prohlížeče](../../tests/test_openai.py)

## Volba modelů

Oba recenzenti doporučili **`gpt-live-transcribe` pro záložní český přepis a `gpt-6-luna` Fast přes streamované HTTP pro společný překlad do angličtiny a ruštiny**. Přes HTTP v testu výpadku selhal jeden překlad a následující dvě věty se zobrazily. Překlad přes WebSocket měl v krátkých živých relacích nižší p95. [Časy, počty úspěšných pokusů a nastavení](../../README.md#výsledky-testů-na-české-řeči)

Gemini doporučil zachovat Web Speech jako první volbu. Claude doporučil porovnat jej při přehrání stejných nahrávek v reálném prohlížeči a umožnit provozovateli zvolit serverový přepis už při spuštění. Při revizi měli oba k dispozici živé měření záložního `/ws/audio`. Následný pokus přes primární `/ws/transcript` v desktopovém Chromu přinesl český finální přepis v 15/16 relací. Ve druhém průchodu byl medián prvního českého výsledku 0,63 s od začátku řeči. Čas do zobrazení EN a RU touto cestou i výkon Safari zůstávají otevřené. [Výsledky primárního Web Speech](2026-11-29-cs-web-speech.json) · [Příprava benchmarku záložní cesty](../harness.js#L7)

Pro experiment přes OpenRouter se oba shodli na **`microsoft/mai-transcribe-2` a `z-ai/glm-5.3-flash`**. V živém pokusu přijal OpenRouter dávkové zvukové úseky. Při odesílání stále delšího úseku po 2,4 s prošlo finální kontrolou 7/8 klipů. Při odeslání po pauze prošlo 8/8 za cenu delšího čekání na první pár. Nativní streamingový model Microsoftu přes vyzkoušené rozhraní dostupný nebyl. [Naměřené výsledky](2026-11-29-cs-captions.json) · [Streamingový model u Microsoftu](https://microsoft.ai/news/our-first-streaming-transcription-model/)

Na posuzované verzi prošlo 263 testů v pytest včetně kontrol v Chromiu. Všech 51 klientských scénářů prošlo také při samostatném spuštění v Node.js 24.
