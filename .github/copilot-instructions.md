# Regole di Contesto e Sviluppo per Copilot: Progetto ExaCoreAi

# Lingua da usare RISPETTA SEMPRE QUESTE REGOLE!
* Quando ti chiedo qualcosa a cui devi rispondere, rispondi sempre in lingua Italiana
* I ragionamenti se puoi falli sempre in lingua Italiana
* Il codice deve essere sempre in lingua Inglese, tipoco linguaggio tecnico di programmazione.

## 0. Risparmiare token 
* Non analizzare mai i file contenuti in cartelle .venv, .git, .vscode, .idea, __pycache__, build, dist, logs, tmp e simili.
* Anche se te lo chiedo non analizzare mai queste folder o file contenuti in esse! Non rilevarle nemmeno se te lo chiedo.

## 1. Contesto del Progetto
ExaCoreAi è un architettura modulare progettata per distribuire e gestire ambienti Python isolati chiamati microservizi
per gli addon di Blender come HDRi Maker. L obiettivo primario è eseguire framework AI pesanti come PyTorch e Diffusers
in un processo totalmente separato. Questo approccio previene i conflitti di dipendenze con l interprete Python nativo
di Blender ed evita il blocco o il crash dell interfaccia utente.
.
## 2. Architettura di Riferimento
* Magazzino Remoto: Repository GitHub che ospita file ZIP contenenti motori Python standalone per Windows, macOS e Linux,
* accompagnati da un file exa_manifest.json che mappa gli URL di download diretto. Bootstrapper Locale cartella
* exa_service_builder: Modulo integrato nell addon di Blender. Contiene un file di configurazione service_config.json,
* uno script Python puro installer.py per la logica di rete ed estrazione, e un interfaccia Blender installer_ops.py per
* l interazione con l utente. Microservizio Worker: Uno script Python che viene eseguito fisicamente all interno dell
* ambiente isolato. Si occupa di caricare i modelli AI, elaborare i dati e restituire i risultati a Blender.

## 3. Direttive Generali di Sviluppo

* Separazione Ingegneristica: Mantieni sempre una distinzione netta tra il codice specifico di Blender basato su bpy e
* la logica Python standard. Il codice di rete, di estrazione e il worker isolato non devono avere alcuna dipendenza
* dalle librerie interne di Blender.
*
* Esecuzione Asincrona: Nessuna operazione pesante download, installazione o calcolo AI deve mai bloccare il thread
* principale di Blender. Utilizza tassativamente threading e operatori modali bpy.types.Operator con timer per aggiornare
* l interfaccia utente.
*
* Isolamento Ambientale: Tutte le installazioni di pacchetti tramite pip devono essere circoscritte alla cartella del
* microservizio. Usa il modulo subprocess per invocare l eseguibile Python isolato passando liste concatenate di librerie
* in un singolo comando per ottimizzare la risoluzione delle dipendenze.
*
* Gestione Dinamica dei Percorsi: Non scrivere mai percorsi assoluti nel codice o nei file JSON. Usa sempre os.path per
* costruire i percorsi a runtime basandoti sulla posizione effettiva dell addon nel computer dell utente.
*
* Messaggi Utente in Inglese: tutti i messaggi mostrati all utente finale (UI, pannelli, errori, warning, stato, errori
* persistiti) devono essere sempre in lingua inglese, chiari e non troppo tecnici, con un suggerimento azionabile
* (es. "Check your internet connection and try again."). I dettagli tecnici (URL, eccezioni, codici, traceback) vanno
* solo nei log, non nel messaggio principale.
*

## 4. Importazione moduli python
* Per importare una funzione o una classe o qualsiasi altra cosa che è parte costruita nel progetto, usa sempre il . relativo.
* Esempio: Se siamo nello stesso package non utilizzeremo mai il nome del pacakge, ma il . relativo.
* Se siamo in un package figlio useremo .. per risalire di un livello e così via.
* Questo perchè in oltre Blender non gestisce bene i pacchetti python e quindi per evitare errori di importazione è meglio usare sempre il . relativo.

## 5. Commenta il codice in maniera chiara e sempre in inglese.
* Commenta il codice

## 6. Docstrings
* Usa sempre docstrings per tutte le funzioni, classi e metodi. Le docstrings devono essere in inglese e seguire lo standard 
* PEP 257. Rigorosamente in Inglese

## 7. Try/Except
* Non abusare di questo, gli errori vanno gestiti, ma blocchi di codice intero raramente vanno messi in try/except. 
* Usa try/except solo dove è necessario e gestisci l'errore in maniera chiara e precisa.

# 8. Classe operatore
* La classe EXAAICORE_OT_installer quando viene chiamata ha già come input il path dove deve installare la folder, quindi
* non modificare mai il path, se esso non è compilato la classe si blocca e non parte, non sono concesse alternative.