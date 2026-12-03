# Czech Live Translator

Jednoúčelová webová aplikace pro živý překlad české řeči do angličtiny a
ruštiny. Nemá volbu enginu, modelu, jazyků ani velikosti audio bloků. Hlavní STT
je **Web Speech** (`cs-CZ`, continuous, interim). Server dostává české
přepisy. Správce nasazení volí Google nebo OpenAI pro překlad a pro záložní
přepis mikrofonu. Výchozí poskytovatel je Google. API klíč zůstává na serveru.

Při výběru poskytovatele pomohou [výsledky testů na české řeči](#výsledky-testů-na-české-řeči).

```text
mikrofon → Web Speech → /ws/transcript (český interim/final)
  → jeden požadavek na překlad přes Gemini nebo GPT-6 Luna
  → {"en": "…", "ru": "…"}

automatická záloha:
mikrofon → /ws/audio (PCM16, mono, 16 kHz)
  → Google Live Transcribe nebo OpenAI Realtime → stejný překlad EN + RU
```

## Pevné chování

- Web Speech posílá průběžné hypotézy i finaly rovnou do překladače. PCM
  zůstává v prohlížeči pro statistiky a kontrolu, zda rozpoznávání nezamrzlo.
- Google záloha používá `gemini-3.5-transcribe-live`, jazyk `cs-CZ` a `VERBATIM`.
  Každý final tak obsahuje jediný řečový úsek, který lze přidat do historie.
- Pro průběžné překlady v režimu Google se používá `gemini-3.1-flash-lite` s minimálním
  thinking. Původní 2.5 v nasazeném projektu vracel 404; dostupnost 3.1 byla
  ověřena skutečným strukturovaným požadavkem.
- V režimu Google se finální přepisy překládají přes `gemini-3.5-flash-lite`.
- EN a RU vzniknou v jednom structured-output požadavku a do prohlížeče dorazí
  atomicky v jednom JSON objektu.
- Rychle se měnící interim hypotézy se slučují na jeden průběžný požadavek a
  jednu nejnovější čekající hodnotu; finální překlady mají vždy přednost.
- Server přijímá audio nejvýše rychlostí reálného času a současně povolí čtyři
  placené relace dohromady na obou cestách **na proces**. Textový vstup má limit
  12 000 znaků, 20 zpráv/s s rezervou 40 zpráv a omezenou frontu finalů.
  Také limiter přihlášení je lokální procesu;
  více workerů nebo replik násobí limity. Pro společný limit je nutná externí
  koordinace; výchozí Docker spouští jeden worker.
  Pokud se tabulka zaplní aktivními blokacemi, nová adresa dostane HTTP 429
  do vypršení první blokace.
- Prohlížeč drží nejvýše 16 000 B odesílaného PCM (0,5 s) a pro text má
  samostatnou frontu se 160 KiB. Server vyrovná krátký výpadek spojením fronty
  až 32 rámců (3,2 s) a řízené rychlosti odesílání. Při zaplnění fronty se
  mikrofon zastaví a na obrazovce zůstane upozornění na možnou mezeru.
- Aplikace neukládá audio ani přepisy. Web Speech může audio zpracovávat přes
  službu výrobce prohlížeče; nejde o záruku offline rozpoznávání.

## Web Speech a automatická záloha

Bez podpory `SpeechRecognition` / `webkitSpeechRecognition` se rovnou spustí
záloha zvoleného poskytovatele. Při chybě rozpoznávací služby nebo alespoň 6 s výraznějšího audia
bez výsledků po dobu 8 s se Web Speech zastaví. Již přijaté finaly se nejprve
dopřeloží, potom se spustí záložní přepis. Během přechodu se nic nenahrává
do skryté fronty; rozpracovaná řeč může chybět a v historii zůstane upozornění.
Délka přechodu závisí na frontě finalů a dostupnosti poskytovatele.
Tlačítkem „Zrušit přepnutí“ lze automatický start zálohy zrušit.

Po deseti sekundách dokončování se zobrazí možnost „Ukončit čekání“.
Bez zásahu dál dobíhají všechny přijaté finální překlady. Ruční ukončení označí
závěr jako nepotvrzený. Odpojení zařízení nebo chyba zpracování mikrofonu také
zastaví snímání. Pokud prohlížeč při přepnutí pozastaví zvuk, nabídne nový Start.
Když prohlížeč zavře spojení během přípravy poskytovatele, server přípravu
zruší a uvolní slot i před zprávou `ready`.

Po tichu (`no-speech`) se běžně ukončený prázdný běh obnoví. Když uživatel
mikrofon zamítne nebo prohlížeč rozpoznávání zruší (`aborted`), přijaté
finaly doběhnou a další snímání vyžaduje stisk tlačítka Spustit. Chyba
překladače nebo spojení se serverem také není důvod zapínat jiné STT.

Stop u Web Speech zavolá `recognition.stop()` a až 3 s přijímá poslední finaly
do `onend`. Ticho (`no-speech`) během této lhůty nechá rozpoznávač doběhnout.
Odvolaný průběžný náhled zmizí hned. Po skončení rozpoznávání aplikace ukončí
textový vstup a dopřeloží frontu. Zbývající hypotéza, chyba nebo vypršení lhůty
označí závěr jako nepotvrzený. Při přepnutí na zálohu se statistiky relace
vynulují a historie zůstane.

Dostupnost i rychlost Web Speech závisí na prohlížeči a jeho službě. Provoz
ověřujte v cílovém prohlížeči; pouhá existence API neznamená funkční backend.
Viz [specifikace Web Speech](https://webaudio.github.io/web-speech-api/).

Rozpoznávač dostává již povolenou mikrofonní `MediaStreamTrack`; nemusí otevírat
druhé snímání. Tuto variantu podporuje
[Chrome od verze 135](https://developer.chrome.com/release-notes/135?hl=en).
Starší implementace nepovinný argument ignorují a použijí výchozí mikrofon.

## Ovládání a živý náhled

Horní lišta obsahuje Start/Stop, fullscreen (ukončení také přes Esc), velikost
textu 18–64 px, světlý/tmavý motiv, sbalení lišty a sledování posledního textu.
Nejde o nastavení překladu: žádná volba modelu, jazyka nebo bufferu se nevrací.
Do localStorage se ukládají pouze tyto prezentační preference, nikdy obsah.

Průběžný EN/RU pár je trvale dostupný nahoře. Pod ním je nejnovější celý final,
starší výsledky následují směrem dolů. Společné záhlaví EN/RU platí pro oba
sloupce na desktopu i mobilu; u jednotlivých vět se hlavičky ani čísla neopakují.
Průběžný panel nejdřív roste dolů do dostupné výšky obrazovky; historii zůstává
malý posouvatelný pruh. Teprve když se text ani tak nevejde, oba jazyky se
automaticky zmenší na největší společnou velikost, která se vejde. Přepočet
reaguje i na změnu okna, fullscreen, sbalení lišty a ruční velikost písma.
Automatické zmenšení platí jen pro interim, nemění uloženou volbu ani finaly.
Po finalu, resetu nebo kratším náhledu se písmo vrací ke zvolené velikosti.
Minimum je 14 px; mimořádně dlouhý text zůstane celý dostupný posouváním,
nikdy se neodřízne. Vypnuté sledování textu se respektuje i při přepočtu.
Rozpracovaný náhled se mění, final přejde do společné historie bez zkracování.
Posunutí historie dolů vypne automatické sledování; nové výsledky potom zachovají
rozečtené místo. Zaškrtnutím „Sledovat text“ se lze vrátit k nejnovějšímu finalu
nahoře. U krátkých promluv může final předběhnout interim.
Pokud interim selže, zůstane viditelné upozornění a mikrofon i finaly pokračují.

Statistiky aktuální relace ukazují délku zachyceného audia, úroveň mikrofonu,
počty zobrazených interim/final párů a počty STT hypotéz/finalů. Časy v ms:

- **STT první** měří dobu od prvního rámce PCM k prvnímu přepisu včetně
  úvodního ticha. Web Speech měří čas v prohlížeči, záložní přepis na serveru.
- **Překlad** zahrnuje poslední překladový požadavek a případné opakování finalu.
- **Čekání** měří dobu ve frontě a slučování před spuštěním překladu.
- **Připojení** měří otevření WebSocketu včetně přípravy záložního přepisu.

Rozhraní používá atomic design bez dalšího frameworku: sdílené CSS tokeny,
atomy tlačítek/ikon/statistik, molekuly jazykového páru a lištu jako organismus.
Prezentační JavaScript je oddělený od životního cyklu audia.

## Automatické dělení řeči v Google záloze

Google automatické VAD je vypnuté. Začátky a konce úseků řídí server přes
`activity_start` / `activity_end`, bez přerušování rozpracovaných odpovědí
novým audiem (`NO_INTERRUPTION`). Nejde o ruční tlačítko ani novou volbu v UI.
Server dělí řeč podle energie PCM. Ve výchozím nastavení po alespoň 2 s
řeči upřednostní 400ms pauzu, po 6 s stačí 200ms pauza. Nejpozději po 12 s
souvislého vstupu odešle `activity_end`, aby nezůstával jeden stále
rostoucí přepis. V hlučném nebo nepřerušovaném vstupu může tento pevný limit
rozdělit i větu; jde o kompromis pro průběžné titulky, nikoli garanci latence
odpovědi Googlu nebo bezchybného rozpoznání.

Žádný audio rámec se nezahazuje, neopakuje ani uměle neprodlužuje. První
`activity_start` předchází již prvnímu vzorku včetně ticha, takže se neodřezává
začátek slova. Před otevřením dalšího úseku server vyčká na `generation_complete`
předchozího úseku, nejvýše 1 s. Zachová pořadí čekajícího audia na témže spojení.
Pokud potvrzení nepřijde, relace se zastaví s `google_timeout`; nepokračuje
potichu s nefunkčním dělením. Celý odesílací krok má navíc timeout 2 s.
Samotný `input_transcription` ani `turn_complete` toto čekání nezkracuje.
Značky jsou výhradně serverové;
prohlížeč dál posílá pouze PCM a Stop. Do historie se jako final ukládá jen
autoritativní `input_transcription`, nikdy spekulativní interim. Toto chování
vychází z [dokumentace ručního VAD](https://ai.google.dev/gemini-api/docs/live-api/live-transcribe#manual-vad-push-to-talk).

Nahrazuje hybridní `audio_stream_end`, při němž se v reálných testech občas
přestaly vracet interimy, zatímco finaly pokračovaly. Pouhé přepnutí značek
bez čekání nestačilo: další `activity_start` mohl předběhnout dokončení úseku
a finaly se zpožďovaly. Dostupnost a latence skutečných výsledků nadále závisí
na Google službě; místní testy nedokážou zaručit její bezchybný provoz.

## Cena a limit relace

Při Web Speech se u zvoleného poskytovatele platí za textový překlad.
Následující ceny jsou pro výchozí režim Google.
Live Transcribe stojí orientačně **$0.009 za minutu audia**, tedy přibližně
**$0.09 za plnou desetiminutovou relaci**. K tomu se přičte textový překlad:

| Model | Vstup / 1M tokenů | Výstup / 1M tokenů |
|---|---:|---:|
| `gemini-3.1-flash-lite` (interim) | $0.25 | $1.50 |
| `gemini-3.5-flash-lite` (final) | $0.30 | $2.50 |

Textová část bývá proti ceně audia malá, ale její přesná cena závisí na délce
řeči a počtu změn interim přepisu. Aktuální ceny vždy ověřte v
[oficiálním ceníku Gemini API](https://ai.google.dev/gemini-api/docs/pricing).

Google omezuje jednu Live Transcribe session na **10 minut**. Server proto po
9 minutách a 45 sekundách zastaví vstup a zahájí dokončování. Stejný ochranný
limit platí pro textové relace Web Speech. Novou relaci lze
spustit po uzavření té předchozí.

Následující pravidla Stop platí pro **Google audio zálohu** (Web Speech viz výše).
Po stisku Stop se ihned vypne mikrofon, tlačítko přejde na „Dokončuji…“ a
už přijaté finaly se dopřeloží. Zcela prázdná relace (žádný odeslaný vzorek ani
přijatý přepis) skončí rovnou bez `activity_end` a bez varování. Rozhoduje
skutečný vstup, nikoli zaokrouhlený čas `00:00` nebo detekce ticha.

Při Stop nebo dosažení limitu server uzavře příjem nového audia a odešle
již přijaté rámce v původním pořadí. Při selhání zápisu ohlásí
`transcription_incomplete` a dál přijímá výsledky již odeslané řeči po dobu až 5 s.
Pokud je fronta překladů plná, během zastavování může přijmout až 32 dalších
potvrzených vět a přeložit je v pořadí. Poslední `activity_end` má na odeslání 2 s.
Pokud poslední rámec uzavřel úsek už při řeči, server rovnou přijímá zbývající
výsledky napříč všemi tahy po dobu až 5 s. Potvrzení `generation_complete`
potřebuje před otevřením dalšího úseku.
[Live Transcribe](https://ai.google.dev/gemini-api/docs/live-api/live-transcribe)
nedokumentuje potvrzení zpracování všech odeslaných vzorků. Pokud Google po Stop
spojení sám řádně neukončí, aplikace po uplynutí této lhůty ohlásí
`transcription_incomplete`, dokončí již přijaté finální překlady a uzavře spojení
kódem 1011. Neodešle úspěšné `ended`. Toto upozornění tedy může přijít i tehdy,
když se poslední překlad zobrazil; úplnost nelze potvrdit pouhým tichem nebo
jedním finalem.

Nepotvrzený závěr se v UI zobrazuje jako kompaktní žluté upozornění, nejvýše
jednou za relaci, se stavem „Zastaveno · závěr nepotvrzen“. Hotové překlady
zůstávají viditelné. Po ukončení se skryje prázdné tělo interim panelu;
při dalším spuštění se opět otevře. Samotné zavření spojení bez `ended` po
odeslaném audiu nepovažuje prohlížeč za úspěšné dokončení Stop.

Pokud po doběhnutí přijatých finalů zbývá průběžný náhled, uloží se do žlutého
upozornění jako **nepotvrzený překlad**, aby nezmizel. Nezvyšuje počet finalů
a není vydáván za dokončený výsledek. Pozdější final přijatý ještě během
dokončování náhled nahradí, takže se nearchivuje dvakrát.

Odpojení prohlížeče ruší rozpracované placené požadavky i během dokončování,
bez dalšího retry. Ukončování má navíc celkový deadline zahrnující odeslání Stop,
příjem a maximální dobu dokončení omezené fronty finalů. Chybějící finální
překlad zůstává označený v historii i po dalších úspěšných výsledcích; při nové
relaci se čistí pouze spekulativní interim, nikoli historie.

## Spuštění

Produkce a CI používají Python 3.12. Pro živé titulky potřebujete klíč
zvoleného poskytovatele. Pro kompletní vývojové testy stačí Python a Node.js 24.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
```

Pro výchozí konfiguraci Google nastavte v `.env` přístupové údaje.

```dotenv
GEMINI_API_KEY=...
APP_PASSWORD=...
AUTH_SECRET=...
```

Potom spusťte:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Aplikace je na `http://localhost:8000`. Mimo localhost vyžaduje přístup k
mikrofonu HTTPS.

## Konfigurace

Proměnné prostředí určují přístup k aplikaci a umístění provozního nastavení.

| Proměnná | Výchozí hodnota | Význam |
|---|---|---|
| `CAPTION_PROVIDER` | `google` | Poskytovatel překladu a záložního přepisu, `google` nebo `openai`. |
| `GEMINI_API_KEY` | — | Serverový klíč pro režim Google. |
| `OPENAI_API_KEY` | — | Serverový klíč pro režim OpenAI. |
| `OPENAI_TRANSLATION_TRANSPORT` | `http` | Streamované Responses přes HTTP, nebo `websocket` pro trvalé spojení v rámci jedné relace. |
| `APP_PASSWORD` | — | Heslo aplikace, pokud je přihlášení zapnuté. |
| `ADMIN_PASSWORD` | — | Samostatné heslo pro správce endpointů. Prázdná hodnota vypne administraci. |
| `ENDPOINT_SETTINGS_PATH` | `data/endpoint-settings.sqlite3` v projektu | Cesta k databázi nastavení. V Dockeru je výchozí adresář `/app/data`. |
| `AUTH_ENABLED` | `true` | `false` použijte jen za důvěryhodnou autentizační proxy. |
| `AUTH_SECRET` | `APP_PASSWORD` | HMAC podpis cookies; v produkci použijte samostatný náhodný secret. |
| `AUTH_COOKIE_NAME` | `translator_auth` | Název autentizační cookie. |
| `AUTH_TOKEN_TTL_SECONDS` | `43200` | Platnost přihlášení v sekundách. |
| `AUTH_COOKIE_SECURE` | podle schématu | V produkci za HTTPS nastavte `true`. |
| `ALLOWED_ORIGINS` | stejný host | Volitelný seznam přesných WebSocket originů oddělený čárkou. |
| `PORT` | `8000` | Port použitý Docker startovacím příkazem. |
| `FORWARDED_ALLOW_IPS` | Uvicorn default | Důvěryhodné proxy pro `X-Forwarded-*`. |

### Přepis a překlad přes OpenAI

Nastavte `CAPTION_PROVIDER=openai` a `OPENAI_API_KEY`. Kontrola
`/health/ready` ověřuje konfiguraci zvoleného poskytovatele. U obou cest
vzniká anglický i ruský titulek v jednom strukturovaném výsledku modelu
`gpt-6-luna` v režimu Fast s `reasoning.effort=none`. První náhled se může
začít překládat ihned. Shodný potvrzený text z téhož úseku může využít již
rozpracovaný nebo ověřený překlad. [Fast mode](https://developers.openai.com/api/docs/guides/fast-mode)

Záložní mikrofon posílá stejné 16kHz PCM jako v režimu Google. Server jej
průběžně převzorkuje na 24 kHz pro `gpt-live-transcribe`, s českým jazykem a
nízkým zpožděním. Na hranici úseku nebo při Stop potvrdí zbývající audio.
Finální text přiřadí podle `item_id` a předá ho k překladu v pořadí řeči.
Pokud přepis některého úseku selže, server ihned oznámí `openai_unavailable`
a prohlížeč uvolní mikrofon. Během dokončování relace mohou ještě přijít věty
z již předaného audia. Aplikace je doručí v pořadí řeči.
[Realtime transcription](https://developers.openai.com/api/docs/guides/realtime-transcription)

Pro měření trvalého spojení nastavte `OPENAI_TRANSLATION_TRANSPORT=websocket`.
Při Start se připraví společné instrukce pomocí `generate: false`. Náhledy a
finaly používají odlišná `stream_id` a navazují na stejný přípravný požadavek.
Při trvalé ztrátě překladového spojení se příjem zastaví. Každá už přijatá
finální věta má v historii svůj překlad nebo vlastní upozornění na chybějící
překlad. Stav u mikrofonu dál ukazuje příčinu ukončení. Novou relaci spustí Start.
[Responses WebSocket mode](https://developers.openai.com/api/docs/guides/websocket-mode)

### Administrace endpointů

Nastavte samostatné náhodné `ADMIN_PASSWORD` odlišné od `APP_PASSWORD` a restartujte aplikaci. Odkaz **Administrace** v horní liště otevře `/admin`. V přihlašovacím dialogu prohlížeče zadejte uživatele `admin` a heslo správce. V produkci používejte HTTPS. Administrace vyžaduje vlastní ověření i při vypnutém přihlašování do překladače.

V detailu `/ws/transcript` lze nastavit maximální délku přepisu. Detail `/ws/audio` nabízí minimální, cílovou a maximální délku úseku. Časové limity průběžných a finálních překladů jsou společné pro oba endpointy. Nová relace načte uložené hodnoty při otevření. Běžící relace dokončí překlad s nastavením, se kterým začala.

V Coolify připojte zapisovatelný trvalý svazek do `/app/data`, aby SQLite databáze přežila výměnu kontejneru při nasazení. První uložení vytvoří databázi. Dokud správce nic neuloží, aplikace používá výchozí hodnoty.

Neplatná uložená hodnota zastaví otevírání nových relací a readiness vrátí
503. V administraci otevřete uvedený endpoint, opravte označená pole a formulář
uložte. Každé uložení kontroluje revizi a zachová hodnoty ostatních polí.
Pokud nelze rozpoznat obsah celého záznamu, formulář výslovně nabídne obnovení
výchozích hodnot. Při poškození samotného souboru SQLite obnovte svazek ze zálohy.

## WebSocket protokol

Jediný audio endpoint je `WS /ws/audio`. Prohlížeč posílá binární raw PCM16 LE,
mono, 16 kHz v interně pevných 100ms blocích. Při zastavení pošle pouze:

```json
{"type":"stop"}
```

Server odpovídá stavem a překlady:

```json
{"type":"ready"}
{"type":"telemetry","kind":"interim","stage":"translating","hypotheses":3,"finals_received":0,"first_stt_ms":850,"queue_ms":350}
{"type":"interim","en":"Hello","ru":"Здравствуйте"}
{"type":"telemetry","kind":"interim","stage":"translated","hypotheses":3,"finals_received":0,"first_stt_ms":850,"queue_ms":350,"translation_ms":450}
{"type":"final","en":"Hello.","ru":"Здравствуйте."}
{"type":"ended"}
```

Chyby mají stabilní kód bez detailů nebo API klíče:

```json
{"type":"error","code":"google_unavailable","recoverable":true}
```

Po terminální chybě mohou dříve přijaté finaly ještě doběhnout před uzavřením.
Každá zpráva `translation_failed` označuje jednu nepřeloženou potvrzenou větu,
i když stejný text zazněl vícekrát. Při výpadku spojení OpenAI mohou tyto zprávy
dorazit po `openai_unavailable` a před uzavřením s kódem `1011`.
`interim_translation_failed` označuje neúspěšný náhled, neukončuje mikrofon a
nemá retry. `transcription_incomplete` označuje neověřený konec vstupu.
`telemetry` neobsahuje přepis ani klíče; časy, které nejsou změřené, chybí nebo
jsou `null`. Zprávy EN/RU zůstávají společné a beze změny.

## Diagnostické logy v Coolify

Kontejner zapisuje při výchozím spuštění řádky `translator {JSON}` přes logger
Uvicornu (INFO, chyby WARNING). Nevyžadují nové env vars ani SDK DEBUG logování.
Každá relace má náhodné serverové `session_id`, každý vybraný překlad `work_id`.
Čas `timestamp` je vždy UTC; čas zobrazený Coolify může používat jinou zónu.

- `session_open`, `session_ready`, `session_stop_requested`,
  `session_disconnect`, `session_close_requested`, `session_close`: životní
  cyklus, cesta `web_speech`, `google_audio` nebo `openai_audio`, close kód a výsledek ukončení.
- `stt_progress`: počty přijatých přepisů a délka vstupu ve znacích. První přepis
  a každý final jsou viditelné; interim souhrn nejvýše jednou za 5 s.
- `translation_started`, `translation_succeeded`, `translation_failed`,
  `translation_cancelled`: vybraný model, čekání ve frontě, délka požadavku,
  čekající finaly a zrušení například kvůli novému finalu nebo ukončení relace.
- `translation_attempt_failed`, `translation_retry`: jednotlivé pokusy,
  HTTP status (např. 429/503), timeout nebo validace JSON. U neplatné odpovědi
  se může objevit bezpečný `finish_reason`, např. `MAX_TOKENS`.
- `translation_reused` označuje final, který převzal ověřený překlad náhledu.
  Souhrn ho vykáže v `final_reused`. Doba požadavku a čekání ve frontě se
  započítají jednou u překladu, který poskytovatel skutečně zpracoval.
- `session_error`: stejný bezpečný chybový kód jako v prohlížeči. Závěrečný
  `session_close` obsahuje počty přijatých, spuštěných, úspěšných, neúspěšných
  a zrušených překladů i retry. `completed` znamená dokončené ukončení relace,
  nikoli záruku úspěchu všech překladů; zkontrolujte také počty selhání.

`first_transcript_ms_since_session` měří čas od otevření serverové relace.
Audio záloha měří `first_stt_ms` od prvního rámce do přepisu a v `audio_bytes`
počítá bajty rámců s dokončeným odesláním poskytovateli. Na textové cestě je počet bajtů nula.
`translation_ms` u finalu zahrnuje i případné opakování. Čas odeslání do
WebSocketu je v serverovém logu, vykreslení lze měřit v prohlížeči.
`provider_usage` obsahuje počty tokenů, pokud je překladový poskytovatel vrátí.
U Gemini výstup zahrnuje i nahlášené tokeny uvažování.
Při zrušení nebo výpadku může být požadavek účtovaný i bez počítadel.

Logy neobsahují přepisy, překlady, audio, cookies, klíče, celé providerové
odpovědi ani texty výjimek. Povolené jsou jen pevné kódy a číselné metriky.
Chyby browserové služby Web Speech a kliknutí na Stop se neposílají novým
diagnostickým protokolem: server vidí přepisy, doručený Stop a odpojení,
neumí ale z nich s jistotou určit důvod chyby uvnitř prohlížeče. Pro tento
případ je stále důležitý screenshot hlášky/statistik nebo konzole prohlížeče.
Historické události před nasazením této diagnostiky nelze zpětně doplnit.

## Docker

```bash
docker build -t czech-live-translator .
docker run --rm --env-file .env -p 8000:8000 czech-live-translator
```

Kontejner běží pod neprivilegovaným uživatelem. `GET /health/live` ověřuje běh
procesu. `GET /health/ready` ověří konfiguraci zvoleného poskytovatele,
přihlášení a čitelnost uloženého nastavení endpointů. Při chybě vrátí
HTTP 503 s tělem `{"status":"not_ready"}`. Kontrola neúčtuje API požadavek.
Důvody chybné konfigurace aplikace zapíše do serverového logu při startu.
Docker `HEALTHCHECK` používá `/health/routing`. Při neplatných uložených hodnotách
vrátí tato kontrola HTTP 200 se stavem `admin_repair`, pokud je zapnutá administrace.
Správce se tak dostane k opravnému formuláři i přes Traefik. Připravenost překladu
zůstane na `/health/ready` červená až do uložení platných hodnot. Při poškození
souboru SQLite nebo chybné konfiguraci vracejí obě kontroly 503.
[Kontroly stavu v Coolify](https://coolify.io/docs/applications/configuration/health-checks)

V Coolify vyberte build pack **Dockerfile**, soubor `/Dockerfile` a port `8000`.
Pokud nastavujete vlastní Healthcheck v Coolify, použijte typ **CMD** a příkaz
`python -m app.healthcheck` (interval 30 s, timeout 5 s, start period 10 s,
3 pokusy). Kontrola používá pouze Python a runtime `PORT`; HTTP kontrola z UI
Coolify vyžaduje `curl` nebo `wget`, které tento malý image neobsahuje.

Za reverzní proxy povolte WebSocket upgrade. Pro HTTPS administraci nastavte
`FORWARDED_ALLOW_IPS` na adresu nebo podsíť důvěryhodné proxy, která posílá
`X-Forwarded-Proto: https`. Při ukládání administrace porovnává schéma
i hostitele. `ALLOWED_ORIGINS` řídí povolené zdroje WebSocketů.

## Kontroly

```bash
python -m compileall app tests
pytest
pytest --cov=app --cov-report=term-missing
node --test tests/frontend-runtime.test.cjs
pip-audit -r requirements.txt
docker build --check .
docker build .
```

CI provádí audit runtime závislostí, pytest (včetně Node regresí nad skutečným
prezentačním a audio skriptem s náhradami browser API), validaci Dockerfile a sestavení
produkčního obrazu. V Chromiu navíc kontroluje, že měření zaznamená dvojici
titulků viditelnou při vykreslení stránky. Testy v CI používají náhrady externích API.

## Výsledky testů na české řeči

Dne 29. listopadu 2026 jsme přehráli osm veřejných českých nahrávek FLEURS v reálném čase přes záložní
cestu `/ws/audio`. Chromium měřilo, kdy divák uvidí překlad splňující předem určená významová kritéria v
**angličtině i ruštině**. Čas prvního páru běží od začátku řeči, čas finálního páru od jejího konce.
Oba časy začínají po otevření relace. Průběžný text může být vidět dříve, než splní obsahovou kontrolu.
Medián (p50) a p95 počítáme z vyhovujících klipů. Sloupce s počty zahrnují všechny pokusy. Malá sada čtené
řeči nepokrývá hlučný rozhovor. Primární Web Speech jsme měřili samostatně v Chromu. Slovní kontrola může
vynechat platnou parafrázi. [Postup spuštění](benchmarks/README.md) ·
[Nahrávky a hodnoticí kritéria](benchmarks/manifest.json)

### Primární český přepis v Chromu

Desktopový Google Chrome 158.0.8127.88 na Linuxu přehrál stejných osm klipů dvakrát přes
nativní Web Speech (`cs-CZ`) a `/ws/transcript`. **Finální český přepis přišel v 15 z 16 relací.**
Při prvním přehrání klipu `1827` detekovala aplikace řeč, ale do osmi sekund nedostala žádný
výsledek (`no-results`). Ve druhém průchodu přišel finální přepis u všech osmi klipů.

| Průchod | Klipy s finálním přepisem | Slovní chyby / referenční slova | WER |
|---|---:|---:|---:|
| První | 7/8 | 34/108 | 31,5 % |
| Druhý | 8/8 | 20/108 | 18,5 % |

V prvním průchodu připadlo 16 chyb na vynechanou větu a 18 chyb na 92 slov v doručených
přepisech. Ve druhém průchodu jsme čas srovnali se zvukem zachyceným přímo v prohlížeči.
První český text dorazil od začátku řeči za **0,63 s v mediánu** (p95 1,29 s).
Finální český text dorazil od konce řeči za **1,42 s v mediánu** (p95 1,54 s).
Všech osm pokusů druhého průchodu vstoupilo do obou výpočtů.

Měření končilo českým přepisem. Pro čas do zobrazení EN a RU přes tuto primární cestu
a pro Safari zatím chybí data. [Výsledky jednotlivých pokusů](benchmarks/results/2026-11-29-cs-web-speech.json) ·
[Postup přehrání v prohlížeči](benchmarks/README.md#primární-web-speech-v-prohlížeči)

### Záložní přepis a překlad v aplikaci

Každá konfigurace prošla stejnými osmi nahrávkami dvakrát. Obě varianty OpenAI používají pro přepis
`gpt-live-transcribe` a pro překlad `gpt-6-luna` v režimu Fast. HTTP a WebSocket v tabulce označují
spojení **překladače**. Google používá `gemini-3.5-transcribe-live`, pro náhled `gemini-3.1-flash-lite` a
pro finální překlad `gemini-3.5-flash-lite`.
[Měření a spotřeba v #16](https://github.com/Rhiz3K/realtime-stt-translator/issues/16)

| Konfigurace | První pár | p50 / p95 (s) | Finální pár | p50 / p95 (s) |
|---|---:|---:|---:|---:|
| Google Gemini | 15/16 | 3,80 / 5,19 | 14/16 | 1,64 / 1,87 |
| OpenAI HTTP | 16/16 | 3,12 / 4,73 | 15/16 | 1,56 / 1,99 |
| OpenAI WebSocket | 16/16 | 2,98 / 3,92 | 14/16 | 1,36 / 1,56 |

První dvojice titulků byla u OpenAI vidět v mediánu za 1,41 s přes HTTP a 1,24 s přes WebSocket
(16 relací na variantu). V tabulce je čas, kdy se v obou jazycích poprvé objevil požadovaný význam.
V každé variantě OpenAI se zobrazil finální překlad ve všech 16 relacích a všechny řádně skončily.
Všechny tři pokusy, které nesplnily finální kontrolu, minuly totéž ruské slovní kritérium u klipu
`1988`. Rozdíl 15/16 proti 14/16 tak sám o sobě nevypovídá o obecné kvalitě překladu.
U Googlu všech 16 relací skončilo chybovým stavem při
Stop. V průchodu s úplnou diagnostikou šlo ve všech osmi případech o nepotvrzený konec audia
(`transcription_incomplete`). Již zobrazené finální překlady se do výsledků počítají.

### OpenRouter a lokální modely z Hugging Face

Pro tento pokus jsme k lokální kopii aplikace připojili experimentální adaptéry. Každou kombinací prošlo
osm klipů jednou. Srovnávací řádek OpenAI proto používá jen první průchod z #16. V nasazení lze přes
`CAPTION_PROVIDER` zvolit Google nebo OpenAI.
[Výsledky po jednotlivých klipech](benchmarks/results/2026-11-29-cs-captions.json)

| Přepis → překlad | První pár | p50 / p95 (s) | Finální pár | p50 / p95 (s) |
|---|---:|---:|---:|---:|
| OpenAI WebSocket (srovnání) | 8/8 | 3,00 / 3,72 | 7/8 | 1,47 / 1,59 |
| MAI s náhledy → GLM 5.3 Flash | 8/8 | 2,96 / 5,57 | 7/8 | 1,95 / 3,26 |
| MAI po pauze → GLM 5.3 Flash | 8/8 | 7,41 / 8,91 | 8/8 | 2,19 / 2,61 |
| MAI po pauze → MiMo v2.6 Flash | 8/8 | 8,44 / 9,60 | 8/8 | 3,04 / 3,38 |
| Parakeet TDT 0.6B v3 → MiMo v2.6 Flash | 8/8 | 4,56 / 8,03 | 7/8 | 2,68 / 13,76 |
| Nemotron 3.5 ASR Streaming 0.6B → GLM 5.3 Flash | 7/8 | 3,97 / 5,77 | 4/8 | 1,92 / 2,26 |
| Parakeet TDT 0.6B v3 → OPUS-MT (česky → anglicky → rusky) | 7/8 | 2,30 / 5,53 | 3/8 | 1,22 / 1,29 |

OpenRouter při měření přijímal soubory pro `microsoft/mai-transcribe-2`. Pro samostatný model
`microsoft/mai-transcribe-2-streaming` vrátil HTTP 400. Varianta s náhledy proto poslala každých 2,4 s
dosud zaznamenaný začátek řečového úseku a při jeho uzavření celý úsek. Na 61,86 s nahrávek připadlo 31
požadavků a 129,66 s odeslaného audia (2,10×). OpenRouter za přepis vykázal 0,00397 USD. Překlad se účtuje
zvlášť. U varianty MAI po pauze s MiMo se dva z osmi klipů po zobrazení překladu uzavřely s chybou relace.
[Model v OpenRouteru](https://openrouter.ai/microsoft/mai-transcribe-2/providers) ·
[Streamingová verze u Microsoftu](https://microsoft.ai/news/our-first-streaming-transcription-model/)

Při samostatném přepisu celých nahrávek měl MAI 6 slovních chyb ze 108 referenčních slov (5,6 %), Whisper
large-v3-turbo 20, lokální Parakeet 29 a Nemotron 46. Oba modely z Hugging Face běžely v INT8 na CPU. Při
kombinaci s MiMo nebo GLM opouštěl počítač jen přepsaný text.
[Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) ·
[Nemotron](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)

Při překladu **referenčního českého textu** do obou jazyků splnil GLM kritéria u 8/8 klipů, MiMo a Qwen
3.8 Flash u 7/8 a lokální OPUS-MT u 5/8. OpenCode Go přímý požadavek titulkové aplikace odmítl a jeho
předplatné vyžaduje provoz typický pro kódovacího agenta.
[Podmínky OpenCode Go](https://opencode.ai/docs/console/go/#where-can-i-use-it)

### Co ukázaly testy výpadků

- **Chyba přepisu během řeči.** Ve verzi `916bd5f` mohl mikrofon po chybě ještě pět sekund
  ukazovat „Poslouchám…“. Po opravě prohlížeč dostane příčinu hned při selhání úseku,
  uvolní mikrofon a může přijmout překlad následující, už odeslané věty.
- **Výpadek překladového WebSocketu.** V testu obou endpointů server přijal čtyři věty.
  Spojení vypadlo při překladu druhé. V historii zůstal první překlad a tři samostatné
  značky chybějícího překladu. Prohlížeč obdržel jednu zprávu `openai_unavailable` před
  uzavřením s kódem `1011`. Stejným testem prošel i výpadek během dokončování po Stop.
  [Regrese na obou endpointech](tests/test_openai.py) · [Kontrola historie v klientu](tests/frontend-runtime.test.cjs)
- **Stop při použití Web Speech.** Regresní testy ověřují, že odvolaný
  náhled zmizí i bez potvrzení serveru a že po `no-speech` rozhodne o dokončení
  událost `end` nebo časový limit. Při včasném `end` po finálním přepisu relace
  skončí bez zbytečného varování. [Zpracování událostí Web Speech](app/static/web-speech.js#L86)

[Úplná revize kódu, priority oprav a doporučení obou recenzentů](benchmarks/results/2026-11-29-code-review.md)

### Doporučená kombinace

- **Pro běžný provoz** doporučujeme `CAPTION_PROVIDER=openai` a `OPENAI_TRANSLATION_TRANSPORT=http`.
  Primárně přepisuje prohlížeč přes Web Speech (`cs-CZ`), záložní přepis obstarává `gpt-live-transcribe`.
  Obě cesty překládá `gpt-6-luna` Fast. Při simulovaném výpadku druhého ze čtyř překladů přes HTTP
  aplikace označila chybějící větu a zobrazila obě následující.
- **Pro co nejrychlejší titulky na stabilním spojení** má smysl přepnout překlad na
  `OPENAI_TRANSLATION_TRANSPORT=websocket`. Ve dvou průchodech měl nejnižší p95 prvního i finálního
  vyhovujícího páru. Příprava spojení však trvala v mediánu 1,21 s oproti 0,89 s u HTTP.
  Trvalý výpadek tohoto spojení ukončí relaci. V historii u každé nepřeložené potvrzené věty
  zůstane upozornění. K pokračování v poslechu je potřeba znovu stisknout Start.
- **Pro experiment s OpenRouterem** vychází `microsoft/mai-transcribe-2` pro přepis a `z-ai/glm-5.3-flash`
  pro oba překlady. Pro živý náhled adaptér každých 2,4 s znovu odeslal dosud přijatou část řečového
  úseku. Medián prvního páru byl blízký OpenAI WebSocketu, ale p95 byl o 1,85 s delší. Pokud divák může
  čekat na dokončení věty, odeslání až po pauze splnilo finální kontrolu u 8/8 klipů a vynechalo opakované
  nahrávání zvuku. [Překladový model GLM](https://openrouter.ai/z-ai/glm-5.3-flash)
