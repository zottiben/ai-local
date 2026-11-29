//! Running llama-server, with the VRAM ceiling actually enforced.
//!
//! This is where [`crate::vram`] stops being advisory. Two guards, because the failure
//! mode is losing the desktop rather than getting an error:
//!
//! 1. Before spawning, the context is computed from the model's own KV geometry and
//!    clamped to what fits. A load that cannot hold a usable context is refused.
//! 2. While loading, VRAM is sampled and the process killed the moment it crosses the
//!    ceiling - because a mis-estimate must not become a dead session.
//!
//! Only one model runs at a time. With ~13 GB of usable budget a second model is not
//! coexistence, it is eviction, so that is what it does.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

use crate::registry::{Fit, Model};
use crate::vram::{self, Budget, CacheType};

/// How long to wait for a model to load before giving up.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(300);

/// How often to sample VRAM while the model loads.
const WATCHDOG_INTERVAL: Duration = Duration::from_millis(200);

/// How long to let a just-evicted server release its port before giving up on it.
const PORT_RELEASE_TIMEOUT: Duration = Duration::from_secs(15);

pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_HOST: &str = "127.0.0.1";

/// A running llama-server, as recorded on disk.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Instance {
    pub pid: u32,
    pub model: String,
    pub path: PathBuf,
    pub host: String,
    pub port: u16,
    /// The window each conversation gets, and the one every harness is told about.
    pub context: u64,
    /// Conversations it serves at once, each with the whole `context`.
    ///
    /// `None` for a state file written before slots were pinned, whose server left
    /// llama.cpp to share one `context` between four.
    #[serde(default)]
    pub slots: Option<u64>,
    pub cache_type: String,
    /// VRAM held by everything else at the moment this model was loaded.
    ///
    /// Recorded so a later launch can budget against what would be free *after*
    /// evicting this one. Reading current usage instead makes the running model look
    /// like a permanent cost and refuses every replacement.
    /// `None` when it could not be measured, which is not the same as zero.
    ///
    /// It has to be an option. As a bare `u64`, zero meant both "never recorded" and
    /// "measured nothing else resident" - and a device that reports all of its memory
    /// free when idle records exactly zero, so the guard against the first case threw
    /// away the second. The budget then fell back to live usage, counting the running
    /// model as a permanent cost and concluding it no longer fits.
    #[serde(default)]
    pub desktop_mib: Option<u64>,
    /// Host memory llama.cpp may hold prompt caches in, in MiB.
    ///
    /// Recorded because it is the one allocation that grows after the launch, so
    /// "what is this server allowed to hold" is otherwise unanswerable from the
    /// outside. `None` for a state file written before it was sized, which is not the
    /// same as a server told to hold nothing.
    #[serde(default)]
    pub cache_ram_mib: Option<u64>,

    /// `--reasoning` this server was launched with.
    ///
    /// A launch-time flag with no per-request equivalent, so the only way to know
    /// whether the resident model is thinking is to have written it down. The eval
    /// harness compares reasoning arms and would otherwise have to restart the model
    /// for every task to be sure which mode it was in.
    #[serde(default = "unknown_reasoning")]
    pub reasoning: String,

    /// The publisher's sampling this server was given as its defaults.
    ///
    /// `None` when there were none to give, so the GGUF's own `general.sampling.*` and
    /// then llama.cpp's defaults decide - and for a state file written before this was
    /// recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<crate::sampling::Sampling>,

    /// The file its output goes to, when it has one.
    ///
    /// `None` for a server a service manager runs, whose output is in the service's
    /// log, and for a state file written before this was recorded. Not assumed from
    /// [`log_path`], because every background start reuses that file: what is there
    /// for a model the service loaded is some earlier server's output, and showing it
    /// as this one's would be wrong.
    #[serde(default)]
    pub log: Option<PathBuf>,

    /// The boot of the machine it was started in.
    ///
    /// The record is kept where nothing clears it, so it can outlive a reboot, after
    /// which its pid may be some other process's: taken on trust, it would show a
    /// server that is not there, and the next launch would evict - kill - whatever has
    /// that pid now. `None` when the boot could not be read, and for a state file
    /// written before this was recorded, which leaves the pid alone to decide.
    #[serde(default)]
    pub boot: Option<String>,
}

/// What to assume for a state file written before `reasoning` was recorded.
fn unknown_reasoning() -> String {
    "?".to_owned()
}

impl Instance {
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }
}

/// The budget a launch should be planned against.
///
/// With a model already running, that is the baseline recorded when it started, since
/// starting another evicts it. Planning against current usage would count the outgoing
/// model's VRAM as unavailable and refuse every swap.
///
/// The configured context cap is applied here rather than at the spawn, because every
/// figure a user or a harness is shown has to be the one a launch would actually take.
/// `model ls`, the gateway's catalogue and the window Pi compacts against all come
/// through this function; capping only the spawn would advertise a window the server
/// does not have.
///
/// # Errors
/// If VRAM usage cannot be read and no instance is running to supply a baseline, or
/// the config cannot be parsed.
pub fn budget_for_next_launch() -> anyhow::Result<Budget> {
    // The ceiling comes from the device: a 16 GB card and a 64 GB Mac cannot share a
    // hardcoded constant.
    let mut budget = Budget::for_device(&crate::primary_device()?)
        .capped_at(Some(crate::config::Config::load()?.max_context));

    // With a model already resident, that memory is not a permanent cost - starting
    // another evicts it - so budget against the baseline recorded when it loaded.
    if let Some(instance) = running()?
        && let Some(baseline) = instance.desktop_mib
    {
        budget.desktop_mib = baseline;
    }
    Ok(budget)
}

/// [`budget_for_next_launch`], or an estimate when the device cannot be probed.
///
/// For the commands that only *describe* what fits - the model list, the picker, the
/// gateway's catalogue. Refusing to list anything because the device probe failed would
/// be worse than an estimate, so they fall back to the live VRAM reading against the
/// discrete-card budget, and to 900 MiB of desktop when even that is unreadable. A
/// launch never uses this: it calls [`budget_for_next_launch`] and fails instead.
#[must_use]
pub fn budget_or_estimate() -> Budget {
    budget_for_next_launch().unwrap_or_else(|_| Budget::new(crate::vram_used_mib().unwrap_or(900)))
}

/// Where the running-instance record lives: beside the config, where nothing clears it
/// while the server runs.
///
/// It was kept in [`runtime_dir`] for being cleared at a reboot. But macOS's `dirhelper`
/// also empties `TMPDIR` of every file not changed for three days, each night at 03:35,
/// and reading one does not count: a model service started on a Tuesday lost its
/// record that Saturday while it went on serving, so `ps` showed nothing, and the
/// gateway, starting the model it could no longer see, found the port taken. A record
/// that outlives a reboot is told apart by [`Instance::boot`] instead.
///
/// # Errors
/// If neither `XDG_CONFIG_HOME` nor `HOME` is set.
pub fn state_path() -> anyhow::Result<PathBuf> {
    Ok(crate::config::Config::path()?.with_file_name("server.json"))
}

/// The directory for what describes only this boot: `XDG_RUNTIME_DIR`, or `TMPDIR` on
/// macOS, which sets no such variable.
fn runtime_dir() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("ailocal")
}

/// Where a server started in the background writes its output.
///
/// One file, truncated by each start, in [`runtime_dir`], since it describes this boot.
///
/// # Errors
/// If no suitable directory can be determined.
pub fn log_path() -> anyhow::Result<PathBuf> {
    Ok(runtime_dir().join("server.log"))
}

/// This boot of the machine, read once per process.
fn boot() -> Option<String> {
    static BOOT: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    BOOT.get_or_init(read_boot).clone()
}

fn read_boot() -> Option<String> {
    let id = if cfg!(target_os = "macos") {
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "kern.bootsessionuuid"])
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).into_owned())?
    } else {
        std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?
    };
    let id = id.trim();
    (!id.is_empty()).then(|| id.to_owned())
}

/// Whether a process is still alive.
///
/// `kill(pid, 0)` rather than `/proc/<pid>`: it is portable, and there is no `/proc` on
/// macOS - where the directory check would silently report every process as dead, so
/// `ps` would show nothing running and a second model would load on top of the first.
fn is_alive(pid: u32) -> bool {
    let Ok(raw) = i32::try_from(pid) else {
        return false;
    };
    let Some(target) = rustix::process::Pid::from_raw(raw) else {
        return false;
    };
    // Err(ESRCH) means no such process; Err(EPERM) means it exists but is not ours,
    // which still counts as alive.
    !matches!(
        rustix::process::test_kill_process(target),
        Err(rustix::io::Errno::SRCH)
    )
}

/// The currently running instance, if there is one.
///
/// A record whose process has died, or that an earlier boot left, is cleaned up rather
/// than reported, so a crashed server or a reboot does not leave `ps` lying.
///
/// # Errors
/// If a state file exists but cannot be read, parsed or copied.
pub fn running() -> anyhow::Result<Option<Instance>> {
    running_at(
        &state_path()?,
        &runtime_dir().join("server.json"),
        boot().as_deref(),
    )
}

/// The instance the record at `path` describes, or failing that the one an older
/// ailocal kept at `old`, if it is still running in this `boot`.
///
/// A server found only at `old` is recorded at `path` too, so that one an older
/// ailocal started is still seen - and evicted, and stopped - by this one, and is no
/// longer at the mercy of the sweep. Without that, an update left a model running that
/// nothing could see, holding the port the next one needs. The original stays for the
/// older processes still running, such as an open window, which can also start a
/// model after this one last wrote its own record.
fn running_at(path: &Path, old: &Path, boot: Option<&str>) -> anyhow::Result<Option<Instance>> {
    if let Some(instance) = live(path, boot)? {
        return Ok(Some(instance));
    }
    let Some(instance) = live(old, boot)? else {
        return Ok(None);
    };
    write_record(path, &instance)?;
    Ok(Some(instance))
}

/// The instance the record at `path` describes, if it is still running in this `boot`.
/// A record that is not is removed.
fn live(path: &Path, boot: Option<&str>) -> anyhow::Result<Option<Instance>> {
    let raw = match std::fs::read_to_string(path) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(anyhow::Error::new(e).context(format!("reading {}", path.display()))),
    };

    let instance: Instance =
        serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    let this_boot = match (instance.boot.as_deref(), boot) {
        (Some(then), Some(now)) => then == now,
        _ => true,
    };
    if this_boot && is_alive(instance.pid) {
        Ok(Some(instance))
    } else {
        std::fs::remove_file(path).ok();
        Ok(None)
    }
}

fn record(instance: &Instance) -> anyhow::Result<()> {
    write_record(&state_path()?, instance)
}

fn write_record(path: &Path, instance: &Instance) -> anyhow::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(instance)?)
        .with_context(|| format!("writing {}", path.display()))
}

/// Signal a process and wait for it to actually exit.
fn terminate(pid: u32) -> anyhow::Result<()> {
    let Ok(raw) = i32::try_from(pid) else {
        anyhow::bail!("implausible pid {pid}")
    };
    let Some(target) = rustix::process::Pid::from_raw(raw) else {
        anyhow::bail!("implausible pid {pid}")
    };

    // SIGTERM first so llama-server can release the GPU cleanly.
    rustix::process::kill_process(target, rustix::process::Signal::TERM).ok();
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if !is_alive(pid) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    rustix::process::kill_process(target, rustix::process::Signal::KILL).ok();
    Ok(())
}

/// [`terminate`] for a process we spawned and still hold.
///
/// A child we have not waited on stays a zombie after it exits, and `kill(pid, 0)`
/// answers for a zombie - so `terminate` would sit out its whole grace period on a
/// server that was already gone. Reaping through the handle also means the pid is
/// never signalled after it has been released for reuse.
fn terminate_child(child: &mut std::process::Child) -> anyhow::Result<()> {
    if child.try_wait()?.is_some() {
        return Ok(());
    }
    if let Some(target) = i32::try_from(child.id())
        .ok()
        .and_then(rustix::process::Pid::from_raw)
    {
        rustix::process::kill_process(target, rustix::process::Signal::TERM).ok();
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if child.try_wait()?.is_some() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    child.kill().ok();
    child.wait()?;
    Ok(())
}

/// Stop the running instance, returning what was stopped.
///
/// # Errors
/// If the state file cannot be read or the process cannot be signalled.
pub fn stop() -> anyhow::Result<Option<Instance>> {
    let Some(instance) = running()? else {
        return Ok(None);
    };
    terminate(instance.pid)?;
    std::fs::remove_file(state_path()?).ok();
    Ok(Some(instance))
}

/// Knobs for a launch.
#[derive(Debug, Clone)]
pub struct Options {
    /// Requested context. Clamped down to what fits; `None` means "as much as fits".
    pub context: Option<u64>,
    pub host: String,
    pub port: u16,
    pub cache: CacheType,
    /// Bearer token llama-server requires on requests, if any.
    pub api_key: Option<String>,
    /// `auto`, `on` or `off` - see [`crate::config::Config::reasoning`].
    pub reasoning: String,
    /// Token ceiling on thinking; `-1` leaves it unrestricted.
    pub reasoning_budget: i64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context: None,
            host: DEFAULT_HOST.to_owned(),
            port: DEFAULT_PORT,
            cache: CacheType::Q8_0,
            api_key: None,
            reasoning: "auto".to_owned(),
            reasoning_budget: -1,
        }
    }
}

impl Options {
    /// Options taking their defaults from the config file.
    ///
    /// # Errors
    /// If the configured cache type is not one llama.cpp accepts.
    pub fn from_config(config: &crate::config::Config) -> anyhow::Result<Self> {
        Ok(Self {
            cache: config.cache_type.parse()?,
            reasoning: config.reasoning.clone(),
            reasoning_budget: config.reasoning_budget,
            ..Self::default()
        })
    }
}

/// Decide what context to launch with, refusing loads that cannot work.
///
/// # Errors
/// If the model cannot hold a usable context, or a requested context does not fit.
pub fn plan_context(model: &Model, budget: &Budget, opts: &Options) -> anyhow::Result<u64> {
    let fit = crate::registry::assess(
        model.kv,
        model.trained_context,
        budget,
        opts.cache,
        model.size_mib,
    );

    let ceiling = match fit {
        Fit::Fits(ctx) => ctx,
        Fit::ContextTooSmall(ctx) => anyhow::bail!(
            "{} only holds {ctx} tokens of context here, which is not usable",
            model.name
        ),
        Fit::WeightsTooLarge => anyhow::bail!(
            "{} needs {} MiB of weights but only {} MiB is available",
            model.name,
            model.size_mib,
            budget.available_mib()
        ),
        Fit::Unknown => anyhow::bail!(
            "cannot read {}'s metadata, so cannot prove it is safe to load",
            model.name
        ),
    };

    let capped_by_config = model.kv.is_some_and(|kv| {
        budget.context_cap.is_some_and(|cap| {
            cap == ceiling
                && budget
                    .capped_at(None)
                    .max_context(&kv, opts.cache, model.size_mib)
                    .map(|hardware| model.trained_context.map_or(hardware, |t| hardware.min(t)))
                    .is_some_and(|without_cap| without_cap > cap)
        })
    });

    match opts.context {
        None => Ok(ceiling),
        Some(want) if want <= ceiling => Ok(want),
        // A request the configuration refuses, not one the hardware does. Raising the
        // cap rather than overriding it here keeps one answer to "how big is the
        // window": the harnesses were told this number too.
        Some(want) if capped_by_config => anyhow::bail!(
            "requested {want} tokens of context but max_context is {ceiling}; raise it \
             with `ailocal config max-context {want}` if the latency is worth it"
        ),
        Some(want) if model.trained_context == Some(ceiling) => anyhow::bail!(
            "requested {want} tokens of context but {} was trained for {ceiling}",
            model.name
        ),
        Some(want) => anyhow::bail!(
            "requested {want} tokens of context but only {ceiling} fits within the \
             {} MiB ceiling; over-committing GPU memory can take down the desktop",
            budget.ceiling_mib
        ),
    }
}

/// What was asked for when serving a model by name.
#[derive(Debug, Clone)]
pub struct Launch {
    /// Model name as the registry lists it.
    pub name: String,
    /// Context to launch with; `None` takes the largest that fits.
    pub context: Option<u64>,
    pub host: String,
    pub port: u16,
    /// `auto`, `on` or `off`; `None` takes the configured value.
    pub reasoning: Option<String>,
}

/// A launch with every decision made and nothing yet spawned.
///
/// Split from the spawn so a refusal - the model is not installed, or the context asked
/// for does not fit - reaches the user before anything claims to be starting, and so
/// the context and the eviction can be shown first.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub model: Model,
    pub budget: Budget,
    pub opts: Options,
    /// The context it will launch with.
    pub context: u64,
    /// The model that starting this one will stop, if one is loaded.
    pub evicting: Option<String>,
}

/// Decide everything about serving a model by name, without starting it.
///
/// # Errors
/// If no such model is installed, the budget cannot be measured, or the model cannot
/// hold the context asked for.
pub fn prepare(config: &crate::config::Config, launch: &Launch) -> anyhow::Result<Prepared> {
    let models = crate::registry::scan(&config.models_dir)?;
    let model = models
        .into_iter()
        .find(|m| m.name == launch.name)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no model named {:?}; `ailocal model ls` shows what is installed",
                launch.name
            )
        })?;

    // Against what will be free after any eviction, not against current usage.
    let budget = budget_for_next_launch()?;
    let opts = Options {
        context: launch.context,
        host: launch.host.clone(),
        port: launch.port,
        reasoning: launch
            .reasoning
            .clone()
            .unwrap_or_else(|| config.reasoning.clone()),
        ..Options::from_config(config)?
    };
    let context = plan_context(&model, &budget, &opts)?;
    let evicting = running()?.map(|i| i.model);

    Ok(Prepared {
        model,
        budget,
        opts,
        context,
        evicting,
    })
}

impl Prepared {
    /// Launch it in the background. See [`start`].
    ///
    /// # Errors
    /// As [`start`].
    pub fn start(&self) -> anyhow::Result<Instance> {
        start(&self.model, &self.budget, &self.opts)
    }

    /// Launch it in the background and hand back the process, for a caller that goes
    /// on running and so has to wait on it.
    ///
    /// [`Prepared::start`] drops the handle because the command calling it exits a
    /// moment later and the server is reparented. A long-lived caller - the console -
    /// that dropped it would keep a zombie once the server exited, and `kill(pid, 0)`
    /// answers for a zombie: a server that died would still be reported as running,
    /// and stopping or evicting it would sit out the whole grace period first.
    ///
    /// # Errors
    /// As [`start`].
    pub fn start_owned(&self) -> anyhow::Result<(Instance, std::process::Child)> {
        spawn(&self.model, &self.budget, &self.opts, Stdio::LogFile)
    }
}

/// Launch llama-server for `model`, evicting anything already running.
///
/// # Errors
/// If the model cannot be served safely, the binary is missing, or it fails to become
/// healthy before the timeout.
pub fn start(model: &Model, budget: &Budget, opts: &Options) -> anyhow::Result<Instance> {
    let (instance, child) = spawn(model, budget, opts, Stdio::LogFile)?;
    // Deliberately not waited on: dropping a std::process::Child does not kill it, so
    // the server outlives this command. It does still die on SIGHUP when the terminal
    // closes, which is what `run_foreground` under systemd is for.
    drop(child);
    Ok(instance)
}

/// Run llama-server in the foreground, returning when it exits.
///
/// This is the form a service manager wants: one process to supervise, restart and
/// collect logs from, rather than a command that forks and returns. Terminating this
/// process terminates the model.
///
/// # Errors
/// If the model cannot be served safely or fails to become healthy.
pub fn run_foreground(model: &Model, budget: &Budget, opts: &Options) -> anyhow::Result<()> {
    let (instance, mut child) = spawn(model, budget, opts, Stdio::Inherit)?;
    println!(
        "{} up at {} with {} context",
        instance.model,
        instance.base_url(),
        instance.context
    );

    let status = child.wait().context("waiting for llama-server")?;
    std::fs::remove_file(state_path()?).ok();
    anyhow::ensure!(status.success(), "llama-server exited with {status}");
    Ok(())
}

/// Where llama-server's output should go.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stdio {
    /// A log file, so a detached server's output is still recoverable.
    LogFile,
    /// Our own stdio, so a service manager collects it into the journal.
    Inherit,
}

/// Plan, evict, spawn and wait for health, returning the live child.
fn spawn(
    model: &Model,
    budget: &Budget,
    opts: &Options,
    stdio: Stdio,
) -> anyhow::Result<(Instance, std::process::Child)> {
    let context = plan_context(model, budget, opts)?;
    // Read before the eviction below, so a damaged file costs this launch and not the
    // model that is serving.
    let sampling = crate::sampling::load(&model.path)?.filter(|s| !s.is_empty());

    // Single-tenant: the budget cannot hold two models, so this is eviction. Done only
    // after plan_context has accepted the new load, so a refusal never costs the
    // model that was already serving.
    if let Some(old) = running()? {
        terminate(old.pid)?;
        std::fs::remove_file(state_path()?).ok();
        wait_for_vram_release(old.desktop_mib.unwrap_or(budget.desktop_mib));
    }

    // A port someone else holds makes this spawn doomed *and* silently wrong.
    // llama-server fails to bind and exits, but the health poll below then answers
    // from whoever does own the port, so a dead child gets recorded as the running
    // instance - and `ps`, `status` and the catalogue a harness reads all describe a
    // server that does not exist. Seen for real on 2026-09-14: the model service was
    // 19s into restarting when the gateway took a request, and pi was left compacting
    // against a 128k window on a server serving 65536.
    wait_for_free_port(&opts.host, opts.port, PORT_RELEASE_TIMEOUT)?;

    let log = log_path()?;
    if let Some(dir) = log.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let out = std::fs::File::create(&log).with_context(|| format!("creating {}", log.display()))?;

    // Sampled after eviction, so it reflects the desktop alone.
    // `ok()` rather than a fallback: a reading that failed is unknown, and recording a
    // guess as though it were measured is what makes the next launch budget wrongly.
    let desktop_mib = crate::vram_used_mib().ok();

    // plan_context refuses a model it cannot measure, so there is always a layout here.
    let slots = model.kv.map_or(1, |kv| {
        budget.slots(&kv, opts.cache, model.size_mib, context)
    });

    let exe = crate::llama_server()?;
    let mut cmd = std::process::Command::new(&exe);
    // A cache per slot rather than one shared pool, so each conversation owns the
    // window it was promised; see `vram::SLOTS`.
    cmd.arg("-m")
        .arg(&model.path)
        .args(["-ngl", "99"])
        .args(["-np", &slots.to_string()])
        .args(["-c", &(context * slots).to_string()])
        .arg("--no-kv-unified")
        .args(["-ctk", opts.cache.as_llama_arg()])
        .args(["-ctv", opts.cache.as_llama_arg()])
        .args(["--host", &opts.host])
        .args(["--port", &opts.port.to_string()])
        .args(["-a", &model.name])
        .args(["--reasoning", &opts.reasoning])
        .arg("--no-webui");
    if should_lock_weights() {
        cmd.args(["--load-mode", "mlock"]);
    }
    let cache_ram_mib = prompt_cache_mib(model, budget, opts.cache, context, slots);
    if let Some(mib) = cache_ram_mib {
        cmd.args(["--cache-ram", &mib.to_string()]);
    }
    if stdio == Stdio::LogFile {
        cmd.stdout(out.try_clone()?).stderr(out);
    }
    if opts.reasoning_budget >= 0 {
        cmd.args(["--reasoning-budget", &opts.reasoning_budget.to_string()]);
    }
    if let Some(key) = &opts.api_key {
        cmd.args(["--api-key", key]);
    }
    if let Some(sampling) = &sampling {
        cmd.args(sampling.args());
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("starting {}", exe.display()))?;
    let pid = child.id();

    let instance = Instance {
        pid,
        model: model.name.clone(),
        path: model.path.clone(),
        host: opts.host.clone(),
        port: opts.port,
        context,
        slots: Some(slots),
        cache_type: opts.cache.as_llama_arg().to_owned(),
        desktop_mib,
        cache_ram_mib,
        reasoning: opts.reasoning.clone(),
        sampling,
        log: (stdio == Stdio::LogFile).then(|| log.clone()),
        boot: boot(),
    };

    match await_healthy(&mut child, &instance) {
        Ok(()) => {
            record(&instance)?;
            Ok((instance, child))
        }
        Err(e) => {
            terminate_child(&mut child).ok();
            let tail = std::fs::read_to_string(&log)
                .map(|s| {
                    let lines: Vec<&str> = s.lines().collect();
                    lines[lines.len().saturating_sub(8)..].join("\n")
                })
                .unwrap_or_default();
            Err(e.context(format!("llama-server did not come up:\n{tail}")))
        }
    }
}

/// How much host memory llama.cpp may hold prompt caches in.
///
/// Not a default worth inheriting. llama.cpp keeps up to 8192 MiB of evicted slot
/// caches in ordinary memory, which no budget here modelled, and it fills as sessions
/// accumulate: a server that started at 19 GB was measured at 26 GB after a dozen of
/// them. That is the one allocation that grows on its own.
///
/// It matters most exactly where the weights are locked resident, because then this
/// cache and the live KV are the only things left that can be paged, so all of the
/// pressure lands on them. Measured on the M4 Max: a single request that hit this
/// cache decompressed 1513 MB to do it.
///
/// One conversation's worth by our own KV estimate, clamped to what is left after the
/// weights and every slot's live cache. That estimate carries a safety factor and runs
/// about twice what llama.cpp actually stores - a 128k entry it reported as 4362 MiB
/// prices here at roughly double - so one estimated conversation buys about two real
/// ones, which is enough for a single user to return to recent work cheaply.
///
/// Deliberately not more. A prompt cache that pushes the machine into swap costs more
/// than the prefill it saves, and doubling this produced 8160 MiB - within a rounding
/// error of the 8192 default this exists to replace.
///
/// `None` when the model's geometry is unknown, which is the only case where llama.cpp
/// choosing for itself beats a number we would have to invent.
fn prompt_cache_mib(
    model: &Model,
    budget: &Budget,
    cache: CacheType,
    context: u64,
    slots: u64,
) -> Option<u64> {
    let kv = model.kv?;
    let live = kv.cache_mib(cache, context);
    let spare = budget
        .available_mib()
        .saturating_sub(model.size_mib)
        .saturating_sub(live * slots);
    Some(live.min(spare))
}

/// Whether to ask the OS to keep the weights resident.
///
/// On unified memory this is a correction rather than an optimisation. The weights
/// are the same pages the GPU reads, so an idle server is a large, untouched
/// allocation and macOS compresses it like any other - and then the next prompt pays
/// to fault all of it back before it can answer. Measured on an M4 Max on 2026-09-11:
/// 13.4 tok/s on the first request after an idle spell against 97.3 tok/s once
/// resident, with 234 MB decompressed during a single three-second generation.
///
/// On a discrete card the host mapping is scratch the driver has already copied into
/// VRAM. Locking it there would pin the weights a second time, in RAM the machine
/// needs for everything else - fatal on the 8.5 GB box this also runs on.
///
/// A probe that fails answers no, because that is the choice that cannot make things
/// worse.
fn should_lock_weights() -> bool {
    crate::is_unified_memory()
}

/// Wait for `host:port` to be bindable, failing rather than starting a doomed child.
///
/// Binding is the honest test - it is the same syscall llama-server is about to make,
/// so it cannot disagree with what happens a moment later. A short wait rather than an
/// immediate answer because the instance just evicted may still be releasing the port.
///
/// # Errors
/// If something else is still holding the port when the wait runs out.
fn wait_for_free_port(host: &str, port: u16, wait: Duration) -> anyhow::Result<()> {
    let deadline = Instant::now() + wait;
    loop {
        if std::net::TcpListener::bind((host, port)).is_ok() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            anyhow::bail!(
                "{host}:{port} is already in use, so llama-server could not bind it. \
                 A model service that is still starting owns it for a few seconds - \
                 `ailocal ps` and `ailocal service status` say which. If neither shows \
                 one, another program holds it: `lsof -nP -iTCP:{port} -sTCP:LISTEN` \
                 names it."
            );
        }
        std::thread::sleep(WATCHDOG_INTERVAL);
    }
}

/// Give the driver a moment to hand back the evicted model's VRAM.
///
/// The process exiting does not mean the allocation is gone yet, and starting the next
/// model against stale usage is how the watchdog trips on a load that would have fit.
fn wait_for_vram_release(baseline_mib: u64) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        match crate::vram_used_mib() {
            Ok(used) if used <= baseline_mib.saturating_add(512) => return,
            Err(_) => return,
            Ok(_) => std::thread::sleep(WATCHDOG_INTERVAL),
        }
    }
}

/// Wait for the server to answer, killing it if VRAM crosses the ceiling first.
///
/// The watchdog is the reason this is not just a health poll. Estimating capacity
/// wrongly must cost a failed start, never the graphical session.
fn await_healthy(child: &mut std::process::Child, instance: &Instance) -> anyhow::Result<()> {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()?;
    let health = format!("{}/health", instance.base_url());
    let deadline = Instant::now() + STARTUP_TIMEOUT;

    // Only meaningful where VRAM can be sampled cheaply; see `can_poll_vram`.
    let watchdog = crate::can_poll_vram();
    let ceiling = crate::primary_device()
        .map(|d| vram::Budget::for_device(&d).ceiling_mib)
        .unwrap_or(vram::CEILING_MIB);

    while Instant::now() < deadline {
        if let Some(status) = child.try_wait()? {
            anyhow::bail!("llama-server exited during startup ({status})");
        }

        if watchdog
            && let Ok(used) = crate::vram_used_mib()
            && used >= ceiling
        {
            terminate_child(child).ok();
            anyhow::bail!(
                "aborted at {used} MiB of VRAM, over the {ceiling} MiB ceiling - \
                 killed it rather than let it starve the compositor"
            );
        }

        if client
            .get(&health)
            .send()
            .is_ok_and(|r| r.status().is_success())
        {
            return Ok(());
        }
        std::thread::sleep(WATCHDOG_INTERVAL);
    }

    anyhow::bail!("timed out after {STARTUP_TIMEOUT:?}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram::KvLayout;

    fn model(name: &str, size_mib: u64, kv: Option<KvLayout>, trained: Option<u64>) -> Model {
        Model {
            name: name.to_owned(),
            path: PathBuf::from("/tmp/x.gguf"),
            size_mib,
            arch: Some("test".into()),
            trained_context: trained,
            kv,
            sliding_window: false,
        }
    }

    fn qwen3_14b() -> KvLayout {
        KvLayout::dense(40, 8, 128, 128)
    }

    #[test]
    fn defaults_to_the_largest_context_that_fits() {
        let m = model("qwen3-14b", 8836, Some(qwen3_14b()), Some(40_960));
        let ctx = plan_context(&m, &Budget::new(900), &Options::default()).unwrap();
        assert!((32_000..=40_960).contains(&ctx), "got {ctx}");
    }

    #[test]
    fn honours_a_smaller_requested_context() {
        let m = model("qwen3-14b", 8836, Some(qwen3_14b()), Some(40_960));
        let opts = Options {
            context: Some(8192),
            ..Options::default()
        };
        assert_eq!(plan_context(&m, &Budget::new(900), &opts).unwrap(), 8192);
    }

    /// The whole point: asking for the context that killed the desktop must be an
    /// error, not a clamp and definitely not an attempt.
    #[test]
    fn refuses_a_context_that_would_not_fit() {
        let m = model("qwen3-14b", 8836, Some(qwen3_14b()), Some(131_072));
        let opts = Options {
            context: Some(65_536),
            ..Options::default()
        };
        let err = plan_context(&m, &Budget::new(900), &opts).unwrap_err();
        assert!(err.to_string().contains("only"), "unexpected error: {err}");
    }

    #[test]
    fn names_the_config_when_it_is_the_only_reason_a_request_is_refused() {
        let m = model("qwen3-14b", 8836, Some(qwen3_14b()), Some(40_960));
        let budget = Budget::new(900).capped_at(Some(8192));
        let opts = Options {
            context: Some(16_384),
            ..Options::default()
        };
        let err = plan_context(&m, &budget, &opts).unwrap_err();
        assert!(err.to_string().contains("max_context"), "unexpected: {err}");
    }

    #[test]
    fn refuses_a_model_whose_weights_do_not_fit() {
        let m = model("devstral-24b", 13_660, Some(qwen3_14b()), Some(131_072));
        let err = plan_context(&m, &Budget::new(900), &Options::default()).unwrap_err();
        assert!(err.to_string().contains("weights"), "unexpected: {err}");
    }

    /// Unreadable metadata means we cannot prove the load is safe, so we do not try.
    #[test]
    fn refuses_a_model_it_cannot_measure() {
        let m = model("mystery", 4000, None, None);
        let err = plan_context(&m, &Budget::new(900), &Options::default()).unwrap_err();
        assert!(err.to_string().contains("metadata"), "unexpected: {err}");
    }

    fn instance(desktop_mib: u64) -> Instance {
        Instance {
            pid: 1,
            model: "m".into(),
            path: PathBuf::from("/tmp/m.gguf"),
            host: "127.0.0.1".into(),
            port: 8080,
            context: 4096,
            slots: Some(1),
            cache_type: "q8_0".into(),
            desktop_mib: Some(desktop_mib),
            cache_ram_mib: Some(512),
            reasoning: "auto".into(),
            sampling: None,
            log: None,
            boot: None,
        }
    }

    /// A state file from before the log was recorded, as one written by 0.6.3 is,
    /// still reads: its server's output is simply not known to be anywhere.
    #[test]
    fn a_state_file_without_a_log_reads_as_having_none() {
        let mut json = serde_json::to_value(instance(900)).unwrap();
        json.as_object_mut().unwrap().remove("log");
        let read: Instance = serde_json::from_value(json).unwrap();
        assert_eq!(read, instance(900));
        assert_eq!(read.log, None);
    }

    /// macOS deletes what has not changed in `TMPDIR` for three days, so a record kept
    /// there was gone while its server still ran.
    #[test]
    fn the_record_is_kept_where_no_sweep_reaches_it() {
        let path = state_path().unwrap();
        assert_eq!(
            path.parent(),
            crate::config::Config::path().unwrap().parent()
        );
        assert!(
            !path.starts_with(std::env::temp_dir()),
            "{}",
            path.display()
        );
    }

    fn record_at(name: &str, instance: &Instance) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ailocal-serve-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, serde_json::to_string(instance).unwrap()).unwrap();
        path
    }

    /// After a reboot a pid can be anyone's, and the launch that evicts the recorded
    /// server would kill it. Only a record from this boot, or one that cannot tell,
    /// describes a running server.
    #[test]
    fn a_record_from_an_earlier_boot_is_not_a_running_server() {
        let alive = |boot: Option<&str>| Instance {
            pid: std::process::id(),
            boot: boot.map(str::to_owned),
            ..instance(900)
        };
        let none = Path::new("/nonexistent/server.json");
        let path = record_at("earlier.json", &alive(Some("then")));
        assert_eq!(running_at(&path, none, Some("now")).unwrap(), None);
        assert!(!path.exists());

        for (recorded, now) in [
            (Some("now"), Some("now")),
            (None, Some("now")),
            (Some("then"), None),
        ] {
            let path = record_at("this.json", &alive(recorded));
            assert_eq!(
                running_at(&path, none, now).unwrap(),
                Some(alive(recorded)),
                "{recorded:?} {now:?}"
            );
        }
    }

    /// A server an older ailocal started is still seen after an update, by this one
    /// and by the older processes still running - including one such a process starts
    /// after this one last wrote its own record. A live record this one wrote is never
    /// replaced by an older one, and an older one whose server is gone is cleared.
    #[test]
    fn a_record_an_older_ailocal_kept_is_still_read() {
        let serving = |pid: u32, desktop_mib: u64| Instance {
            pid,
            ..instance(desktop_mib)
        };
        let read = |path: &Path| -> Instance {
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
        };
        let mut exited = std::process::Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .spawn()
            .unwrap();
        exited.wait().unwrap();
        let (me, gone) = (std::process::id(), exited.id());

        let old = record_at("old.json", &serving(me, 900));
        let path = old.with_file_name("new/server.json");
        std::fs::remove_file(&path).ok();
        assert_eq!(
            running_at(&path, &old, None).unwrap(),
            Some(serving(me, 900))
        );
        assert!(old.exists());
        assert_eq!(read(&path), serving(me, 900));

        let other = record_at("other.json", &serving(me, 100));
        assert_eq!(
            running_at(&path, &other, None).unwrap(),
            Some(serving(me, 900))
        );

        write_record(&path, &serving(gone, 900)).unwrap();
        assert_eq!(
            running_at(&path, &other, None).unwrap(),
            Some(serving(me, 100))
        );
        assert_eq!(read(&path), serving(me, 100));

        std::fs::remove_file(&path).unwrap();
        let stale = record_at("stale.json", &serving(gone, 900));
        assert_eq!(running_at(&path, &stale, None).unwrap(), None);
        assert!(!stale.exists() && !path.exists());
    }

    #[test]
    fn the_boot_is_known_on_macos_and_linux() {
        let boot = boot().expect("no boot id");
        assert_eq!(read_boot(), Some(boot));
    }

    /// Sized from the model, and well under the 8192 MiB default it replaces.
    #[test]
    fn the_prompt_cache_is_sized_from_the_context_it_serves() {
        let m = model("qwen3-14b", 8836, Some(qwen3_14b()), Some(40_960));
        let budget = Budget {
            ceiling_mib: 40_000,
            desktop_mib: 0,
            context_cap: None,
        };
        let live = m.kv.unwrap().cache_mib(CacheType::Q8_0, 32_768);
        let sized = prompt_cache_mib(&m, &budget, CacheType::Q8_0, 32_768, 1).unwrap();
        assert_eq!(sized, live);

        // The whole point of sizing it: a smaller window must buy a smaller cache,
        // rather than every model inheriting the same 8 GB.
        let half = prompt_cache_mib(&m, &budget, CacheType::Q8_0, 16_384, 1).unwrap();
        assert!(half < sized, "{half} should be under {sized}");
    }

    /// The clamp is the point: inheriting 8 GB of prompt cache is what put a machine
    /// with its weights locked resident into swap, and a cache that pages costs more
    /// than the prefill it was meant to save.
    #[test]
    fn the_prompt_cache_never_spends_memory_the_budget_does_not_have() {
        let m = model("qwen3-14b", 8836, Some(qwen3_14b()), Some(40_960));
        let live = m.kv.unwrap().cache_mib(CacheType::Q8_0, 32_768);

        // A ceiling with almost nothing left once the weights and live cache are in.
        let tight = Budget {
            ceiling_mib: 8836 + live + vram::COMPUTE_BUFFER_MIB + 100,
            desktop_mib: 0,
            context_cap: None,
        };
        let sized = prompt_cache_mib(&m, &tight, CacheType::Q8_0, 32_768, 1).unwrap();
        assert_eq!(sized, 100, "should take only what is spare, got {sized}");
        assert!(sized < live);

        // Every slot holds its own live cache, and each one is memory the prompt
        // cache cannot also have.
        let two = Budget {
            ceiling_mib: tight.ceiling_mib + live,
            ..tight
        };
        assert_eq!(
            prompt_cache_mib(&m, &two, CacheType::Q8_0, 32_768, 2),
            Some(100)
        );
    }

    /// The guard that stops a doomed spawn being recorded as a healthy one.
    ///
    /// Without it llama-server fails to bind, exits, and the health poll answers from
    /// whoever owns the port - so the state file, `ps` and the harness catalogue all
    /// describe a server that is not there.
    #[test]
    fn a_port_someone_else_holds_is_refused_rather_than_spawned_onto() {
        let held = std::net::TcpListener::bind((DEFAULT_HOST, 0)).unwrap();
        let port = held.local_addr().unwrap().port();

        let err = wait_for_free_port(DEFAULT_HOST, port, Duration::from_millis(300)).unwrap_err();
        assert!(err.to_string().contains("already in use"), "{err}");

        // And once it is released, the same call succeeds.
        drop(held);
        assert!(wait_for_free_port(DEFAULT_HOST, port, Duration::from_millis(300)).is_ok());
    }

    /// A model we cannot measure gets no number invented for it.
    #[test]
    fn an_unmeasurable_model_leaves_the_prompt_cache_to_llama_cpp() {
        let m = model("mystery", 4000, None, None);
        assert_eq!(
            prompt_cache_mib(&m, &Budget::new(900), CacheType::Q8_0, 4096, 1),
            None
        );
    }

    /// State files written by an older build have no `reasoning` field, and must still
    /// deserialise - otherwise an upgrade makes `ailocal ps` report nothing running
    /// while llama-server is very much still holding the VRAM.
    #[test]
    fn a_state_file_without_reasoning_still_loads() {
        let older = r#"{"pid":1,"model":"m","path":"/tmp/m.gguf","host":"127.0.0.1",
                        "port":8080,"context":4096,"cache_type":"q8_0","desktop_mib":900}"#;
        let parsed: Instance = serde_json::from_str(older).unwrap();
        assert_eq!(parsed.reasoning, "?");
        assert_eq!(parsed.slots, None, "its server chose its own slots");
    }

    #[test]
    fn base_url_is_built_from_host_and_port() {
        assert_eq!(instance(900).base_url(), "http://127.0.0.1:8080");
    }

    /// A swap must be planned against the baseline recorded when the outgoing model
    /// loaded. Budgeting against live usage counts the model being evicted as an
    /// immovable cost and refuses every replacement.
    #[test]
    fn a_swap_is_budgeted_against_the_post_eviction_baseline() {
        let running = instance(900);
        let budget = Budget::new(running.desktop_mib.unwrap());
        let m = model("qwen3-14b", 8836, Some(qwen3_14b()), Some(40_960));
        assert!(plan_context(&m, &budget, &Options::default()).is_ok());

        // The same model against live usage while gemma4 holds 11317 MiB.
        let naive = Budget::new(11_317);
        assert!(plan_context(&m, &naive, &Options::default()).is_err());
    }

    /// State written before `desktop_mib` existed must still load, and must be
    /// distinguishable from a measurement that came back zero.
    #[test]
    fn older_state_files_without_a_baseline_still_parse() {
        let json = r#"{"pid":1,"model":"m","path":"/tmp/m.gguf","host":"127.0.0.1",
                       "port":8080,"context":4096,"cache_type":"q8_0"}"#;
        let i: Instance = serde_json::from_str(json).unwrap();
        assert_eq!(i.desktop_mib, None, "unrecorded must not read as zero");
    }

    /// A device with nothing else resident records a baseline of zero, and that is a
    /// measurement like any other.
    ///
    /// Treating it as "unknown" is what broke unified memory: the recorded baseline
    /// was discarded, the budget re-measured live with the model already loaded, and
    /// the model that was serving perfectly well was judged not to fit - so it vanished
    /// from the gateway's list and from every harness catalogue built off it.
    #[test]
    fn a_measured_baseline_of_zero_is_still_a_measurement() {
        let json = r#"{"pid":1,"model":"m","path":"/tmp/m.gguf","host":"127.0.0.1",
                       "port":8080,"context":4096,"cache_type":"q8_0","desktop_mib":0}"#;
        let i: Instance = serde_json::from_str(json).unwrap();
        assert_eq!(i.desktop_mib, Some(0));

        // The whole device is available to the next launch, not none of it.
        let budget = Budget {
            ceiling_mib: 20_000,
            desktop_mib: i.desktop_mib.unwrap(),
            context_cap: None,
        };
        let m = model("qwen3-14b", 8836, Some(qwen3_14b()), Some(40_960));
        assert!(
            plan_context(&m, &budget, &Options::default()).is_ok(),
            "a model that is already serving must still be judged to fit"
        );
    }

    /// The bug: llama-server refused qwen3-vl-2b and exited 0.16 s in, but a child
    /// nobody has waited on stays a zombie, and `kill(pid, 0)` answers for a zombie.
    /// `serve` sat out the whole 300 s startup timeout before showing an error that
    /// had been in the log since the first second.
    #[test]
    fn a_server_that_dies_at_startup_is_reported_at_once() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = std::process::Command::new("/bin/sh")
            .args(["-c", "exit 3"])
            .spawn()
            .unwrap();
        let instance = Instance {
            pid: child.id(),
            model: "m".into(),
            path: PathBuf::from("/tmp/m.gguf"),
            host: "127.0.0.1".into(),
            port,
            context: 4096,
            slots: None,
            cache_type: "q8_0".into(),
            desktop_mib: None,
            cache_ram_mib: None,
            reasoning: "off".into(),
            sampling: None,
            log: None,
            boot: None,
        };

        let started = Instant::now();
        let err = await_healthy(&mut child, &instance).unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "took {:?} to notice",
            started.elapsed()
        );
        assert!(err.to_string().contains("exited"), "{err}");
        child.wait().ok();
    }
}
