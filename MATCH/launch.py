"""SokuRL MATCH desktop launcher and headless configuration check."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))

from match_panel_config import CONFIG, GOD_AI, RESPONSIVE_PASSIVE, RULE_AI, MODELS, PACKAGE, Settings, application_root, model_catalog, policy_choices, read_config, write_config
from match_patch_runtime import TH123_SHA256, check_game, check_patch, install_patch, make_session, release_archives


APP_ROOT = application_root()
GOD_WORKER = APP_ROOT/'rl/tools/human_god_worker.py'
PASSIVE_WORKER = APP_ROOT/'rl/tools/human_passive_worker.py'
WORKERS = {'factual63': 'rl/tools/human_policy_worker.py',
           'target_card': 'rl/tools/human_target_card_worker.py'}


def worker_for(name):
    kind = model_catalog()[name]['worker']
    return GOD_WORKER if kind == 'god' else PASSIVE_WORKER if kind == 'passive' else APP_ROOT/WORKERS[kind]


def check_card_mode(settings):
    mode = 0 if settings.disable_cards else 1
    if mode not in model_catalog()[settings.model]['card_modes']:
        raise ValueError(f'{settings.model} does not allow card mode {mode}. Select a permitted mode.')


def python_console():
    return Path(sys.executable).with_name('python.exe')


def runtime_environment():
    env = dict(os.environ)
    if (PACKAGE/'runtime').exists():
        for key in list(env):
            if key.upper().startswith('SOKURL_') or key.upper() in ('PYTHONHOME', 'PYTHONPATH'):
                env.pop(key)
    return env


def preflight(settings, config, *, verify_rule=True):
    executable = check_game(settings.executable, config.parent)
    choices, _ = policy_choices()
    if settings.model not in choices:
        raise ValueError('Select a Lua opponent or a checkpoint ZIP with its matching environment in MATCH/models.')
    check_card_mode(settings)
    if settings.model in RULE_AI and settings.sample:
        raise ValueError('Lua opponents use their own seeded decisions; disable model action sampling.')
    check_patch()
    for relative in ('platform/tools/human_vs_policy.py', 'rl/run.py'):
        if not (APP_ROOT/relative).is_file():
            raise ValueError('MATCH runtime is incomplete: ' + relative)
    if not worker_for(settings.model).is_file():
        raise ValueError('MATCH runtime is incomplete: ' + str(worker_for(settings.model)))
    if settings.model in RULE_AI and verify_rule:
        result = subprocess.run([str(python_console()), '-B', '-X', 'utf8', str(worker_for(settings.model)), '--check'],
                                cwd=APP_ROOT, capture_output=True, text=True, encoding='utf-8',
                                errors='replace', creationflags=subprocess.CREATE_NO_WINDOW, timeout=60,
                                env=runtime_environment())
        try:
            identity = json.loads(result.stdout)
        except ValueError:
            identity = {}
        expected = 'god_ai' if settings.model == GOD_AI else 'responsive_keepaway'
        if (result.returncode or identity.get('policy') != expected
                or identity.get('decision_frames') != 1 or not identity.get('policy_sha256')):
            raise ValueError(f'{settings.model} could not load: {result.stderr.strip()}')
    elif verify_rule:
        model = choices[settings.model]
        with tempfile.TemporaryDirectory(prefix='sokurl-model-check-') as output:
            requests = '\n'.join(json.dumps(row) for row in (
                dict(id=1, kind='describe', bridge=str(check_patch()[1])), dict(id=2, kind='close'))) + '\n'
            result = subprocess.run([str(python_console()), '-B', '-X', 'utf8',
                str(worker_for(settings.model)), '--checkpoint', str(model.checkpoint),
                '--environment', str(model.environment), '--output', output], input=requests,
                cwd=APP_ROOT, capture_output=True, text=True, encoding='utf8', errors='replace',
                creationflags=subprocess.CREATE_NO_WINDOW, timeout=120, env=runtime_environment())
            replies = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
            if result.returncode or len(replies) != 2 or not all(row.get('ok') for row in replies):
                raise ValueError('Model/runtime check failed: ' + (result.stderr or result.stdout).strip())
    return executable, choices[settings.model]


def run_game(settings, config, report, max_frames=0):
    executable, model = preflight(settings, config, verify_rule=False)
    report(f'Original TH123 1.10a verified: {TH123_SHA256}')
    report(f'Preparing isolated game. AI: {settings.model} ({settings.seat})')
    session, bridge = make_session(settings, config.parent, executable)
    game = session/'game'
    output = session/'logs'
    report(f'Session folder: {session}')
    command = [str(python_console()), '-B', '-u', '-X', 'utf8', str(APP_ROOT/'platform/tools/human_vs_policy.py'),
               '--prepared-game', str(game), '--bridge', str(bridge), '--output', str(output),
               '--ai-seat', str(int(settings.seat == 'P2')),
               '--cards-disabled' if settings.disable_cards else '--no-cards-disabled']
    if model is None:
        command += ['--rule-policy-worker', str(worker_for(settings.model))]
    else:
        command += ['--checkpoint', str(model.checkpoint), '--environment', str(model.environment),
                    '--policy-worker', str(worker_for(settings.model))]
        if settings.sample:
            command.append('--sample')
    if max_frames:
        command += ['--max-frames', str(max_frames)]
    process = None
    try:
        # Keep the launcher panel as the log console.
        process = subprocess.Popen(command, cwd=APP_ROOT, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding='utf-8', errors='replace', creationflags=subprocess.CREATE_NO_WINDOW,
                                   env=runtime_environment())
        with process.stdout, (session/'launcher.log').open('w', encoding='utf-8') as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                report(line.rstrip())
        code = process.wait()
        if code:
            raise RuntimeError(f'MATCH stopped with exit code {code}. Details: {output}')
        report(f'Game closed. Logs: {output} | Replays: {game / "replay"}')
    finally:
        if process is None or process.poll() is not None:
            receipt = output/'report.json'
            # If the host could not close the game, keep its archives available.
            if process is None or (receipt.exists() and
                    json.loads(receipt.read_text(encoding='utf-8')).get('cleanup_errors') == []):
                release_archives(game)


def panel(config):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    window = tk.Tk()
    window.title('SokuRL MATCH Launcher')
    window.geometry('780x640')
    window.minsize(690, 585)
    frame = ttk.Frame(window, padding=12)
    frame.pack(expand=True, fill='both')
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    log = ScrolledText(frame, height=12, wrap='word', state='disabled')
    log.grid(row=0, column=0, sticky='nsew', pady=(0, 12))
    log.tag_config('error', foreground='#a42125')

    def log_line(text, error=False):
        log.configure(state='normal')
        log.insert('end', text+'\n', 'error' if error else '')
        log.see('end')
        log.configure(state='disabled')

    status = tk.StringVar(value='Ready')
    try:
        settings = read_config(config)
    except (ValueError, OSError) as error:
        settings = Settings()
        log_line(f'Configuration error: {error}', True)
    exe = tk.StringVar(value=settings.executable)
    sessions = tk.StringVar(value=settings.session_directory)
    model = tk.StringVar(value=settings.model)
    seat = tk.StringVar(value=settings.seat)
    sample = tk.BooleanVar(value=settings.sample)
    cards = tk.BooleanVar(value=settings.disable_cards)

    setup = ttk.LabelFrame(frame, text='Launcher configuration', padding=10)
    setup.grid(row=1, column=0, sticky='ew', pady=(0, 10))
    setup.columnconfigure(1, weight=1)

    def choose_exe():
        selected = filedialog.askopenfilename(parent=window, title='Choose original th123.exe',
                                              filetypes=[('TH123 executable', 'th123.exe'), ('Executables', '*.exe')])
        if selected:
            exe.set(selected)

    def choose_sessions():
        selected = filedialog.askdirectory(parent=window, title='Choose a folder for private game sessions')
        if selected:
            sessions.set(selected)

    for row, (label, value, browse) in enumerate((('Original TH123 executable', exe, choose_exe),
                                                  ('Private session directory', sessions, choose_sessions))):
        ttk.Label(setup, text=label).grid(row=row, column=0, sticky='w', padx=(0, 10), pady=4)
        ttk.Entry(setup, textvariable=value).grid(row=row, column=1, sticky='ew', padx=(0, 8))
        ttk.Button(setup, text='Browse...', command=browse).grid(row=row, column=2)

    options = ttk.LabelFrame(frame, text='Match configuration', padding=10)
    options.grid(row=2, column=0, sticky='ew', pady=(0, 10))
    options.columnconfigure(1, weight=1)
    ttk.Label(options, text='AI opponent').grid(row=0, column=0, sticky='w', padx=(0, 10))
    picker = ttk.Combobox(options, textvariable=model, state='readonly')
    picker.grid(row=0, column=1, sticky='ew', padx=(0, 8))

    def refresh():
        found, issues = policy_choices()
        picker['values'] = tuple(found)
        if model.get() not in found:
            model.set(GOD_AI)
        update_selection()
        for issue in issues:
            log_line(issue, True)
        log_line(f'Found {sum(value is not None for value in found.values())} model bundle(s) in {MODELS}. Lua opponents are built-in options.')

    def open_models():
        MODELS.mkdir(exist_ok=True)
        os.startfile(MODELS)

    ttk.Button(options, text='Refresh', command=refresh).grid(row=0, column=2, padx=(0, 4))
    ttk.Button(options, text='Open models', command=open_models).grid(row=0, column=3)
    ttk.Label(options, text='AI seat').grid(row=1, column=0, sticky='w', pady=(10, 4))
    ttk.Combobox(options, textvariable=seat, values=('P1', 'P2'), state='readonly', width=5).grid(row=1, column=1, sticky='w')
    card_toggle = ttk.Checkbutton(options, text='Disable cards', variable=cards)
    card_toggle.grid(row=2, column=0, sticky='w', pady=5)
    sampling = ttk.Checkbutton(options, text='Sample model actions', variable=sample)
    sampling.grid(row=2, column=1, sticky='w')

    def update_selection(event=None):
        sampling.state(['disabled'] if model.get() in RULE_AI else ['!disabled'])
        if model.get() in RULE_AI:
            sample.set(False)
        window.title(f'SokuRL MATCH Launcher — {model.get()}')
        entry = model_catalog().get(model.get())
        if entry:
            modes = entry['card_modes']
            if len(modes) == 1:
                cards.set(modes[0] == 0)
                card_toggle.state(['disabled'])
            else:
                card_toggle.state(['!disabled'])
            description.set(entry['description'])
        else:
            description.set('Select an installed model.')

    picker.bind('<<ComboboxSelected>>', update_selection)
    description = tk.StringVar()
    ttk.Label(options, textvariable=description, wraplength=620).grid(row=3, column=0, columnspan=4, sticky='w')
    ttk.Label(options, text='In TH123 choose VS PLAYER. Select Marisa on the AI seat.').grid(row=4, column=0, columnspan=4, sticky='w')

    def current():
        return Settings(exe.get().strip(), sessions.get().strip(), model.get(), seat.get(), sample.get(), cards.get())

    def save():
        try:
            snapshot = current()
            check_card_mode(snapshot)
            write_config(config, snapshot)
            log_line(f'Saved configuration: {config}')
            return True
        except (OSError, ValueError) as error:
            log_line(f'Could not save configuration: {error}', True)
            return False

    events = queue.Queue()
    running = False

    def start(operation):
        nonlocal running
        if running:
            return
        if operation == 'launch' and not save():
            return
        snapshot = current()
        running = True
        status.set('Checking configuration...' if operation == 'check' else 'Starting / playing')
        launch.configure(state='disabled')
        check.configure(state='disabled')

        def worker():
            try:
                if operation == 'launch':
                    run_game(snapshot, config, lambda line: events.put(('log', line)))
                else:
                    executable, chosen = preflight(snapshot, config)
                    detail = ('Original Lua controller' if chosen is None else
                              f'Checkpoint: {chosen.checkpoint}\nEnvironment: {chosen.environment}')
                    events.put(('log', f'Verified TH123 1.10a: {executable}\nSHA-256: {TH123_SHA256}\nAI: {snapshot.model}\n{detail}'))
                events.put(('done', 'Ready'))
            except Exception as error:
                events.put(('error', str(error)))
                events.put(('done', 'Check the log above'))

        threading.Thread(target=worker, daemon=True).start()

    def drain():
        nonlocal running
        while True:
            try:
                kind, message = events.get_nowait()
            except queue.Empty:
                break
            if kind == 'done':
                running = False
                status.set(message)
                launch.configure(state='normal')
                check.configure(state='normal')
            else:
                log_line(message, kind == 'error')
        window.after(75, drain)

    toolbar = ttk.Frame(frame)
    toolbar.grid(row=3, column=0, sticky='ew', pady=(0, 8))
    ttk.Button(toolbar, text='Save configuration', command=save).pack(side='left', padx=(0, 6))
    check = ttk.Button(toolbar, text='Verify configuration', command=lambda: start('check'))
    check.pack(side='left')
    ttk.Label(toolbar, textvariable=status).pack(side='right')
    launch = ttk.Button(frame, text='Launch game', command=lambda: start('launch'))
    launch.grid(row=4, column=0, sticky='ew', ipady=11)

    def close():
        if running:
            messagebox.showinfo('MATCH Launcher', 'Close the game window or press F10 in the game before closing the launcher.', parent=window)
        else:
            window.destroy()

    window.protocol('WM_DELETE_WINDOW', close)
    refresh()
    drain()
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--launch', action='store_true')
    mode.add_argument('--install-patch', nargs=2, type=Path, metavar=('BRIDGE', 'LOADER'))
    parser.add_argument('--max-frames', type=int, default=0, help='Optional validation bound for --launch')
    args = parser.parse_args()
    config = args.config.resolve()
    try:
        if args.install_patch:
            install_patch(*args.install_patch)
        elif args.check:
            settings = read_config(config)
            executable, model = preflight(settings, config)
            print(json.dumps(dict(valid=True, executable=str(executable), sha256=TH123_SHA256,
                                  policy=model_catalog()[settings.model]['worker'],
                                  checkpoint=str(model.checkpoint) if model else None,
                                  environment=str(model.environment) if model else None,
                                  settings=asdict(settings)), ensure_ascii=False, indent=2))
        elif args.launch:
            run_game(read_config(config), config, print, args.max_frames)
        else:
            panel(config)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'MATCH: {error}\n')


if __name__ == '__main__':
    main()
