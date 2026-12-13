//! Coordinator-owned optimizer with synchronous replicas over SSH standard streams.
//! A message is bound to a step and rank range. Tensor layout is agreed during the handshake.
use super::*;
use std::{
    io::{BufReader, BufWriter, Read, Write},
    ops::Range,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{mpsc, Mutex},
    time::Duration,
};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    /// Omit host to run another process on this machine.
    pub host: Option<String>,
    pub run: Option<PathBuf>,
    pub binary: Option<PathBuf>,
    #[serde(default = "timeout")]
    pub timeout_seconds: u64,
}
fn timeout() -> u64 {
    1800
}

#[derive(Serialize, Deserialize)]
pub(super) enum Batch {
    Examples(Vec<Row>),
    Policy(Rollout),
}
impl Batch {
    fn len(&self) -> usize {
        match self {
            Self::Examples(rows) => rows.len(),
            Self::Policy(r) => r.samples.len(),
        }
    }
}
pub(super) struct Replica<'a> {
    pub net: &'a Network,
    pub reference: &'a Network,
    pub teacher: Option<&'a Network>,
    pub a: &'a Artifact,
    pub c: &'a Run,
}
#[derive(Default)]
pub(super) struct Update {
    pub gradients: HashMap<String, Tensor>,
    pub loss: f64,
    pub tokens: usize,
}
impl Replica<'_> {
    fn compute(&self, batch: &Batch, range: Range<usize>) -> Result<Update> {
        ensure!(
            range.start < range.end && range.end <= batch.len(),
            "invalid replica range"
        );
        let mut result = Update::default();
        match batch {
            Batch::Examples(rows) => {
                ensure!(
                    self.c.objective != Objective::Grpo && rows.len() == self.c.accumulation,
                    "invalid supervised batch"
                );
                for row in &rows[range] {
                    let (p, t) = encode(self.a, row, &row.answer)?;
                    result.tokens += p.len() + t.len() - 1;
                    result.loss += if self.c.activation_checkpointing {
                        f64::from(self.net.checkpointed_nll(
                            &p,
                            &t,
                            self.c.accumulation,
                            &mut result.gradients,
                        )?)
                    } else {
                        let loss = (supervised(
                            self.net,
                            Some(self.reference),
                            self.teacher,
                            self.a,
                            self.c,
                            row,
                            (p, t),
                        )? / self.c.accumulation as f64)?;
                        self.net.accumulate(&loss, &mut result.gradients, None)?;
                        f64::from(loss.to_scalar::<f32>()?)
                    };
                }
            }
            Batch::Policy(r) => {
                ensure!(
                    self.c.objective == Objective::Grpo && r.samples.len() == self.c.group,
                    "invalid rollout group"
                );
                result.loss = grpo_range(
                    self.net,
                    self.reference,
                    self.c,
                    r,
                    &mut result.gradients,
                    range,
                )?
                .unwrap_or(0.);
            }
        }
        ensure!(result.loss.is_finite(), "nonfinite worker loss");
        Ok(result)
    }
}

fn send_json(out: &mut impl Write, value: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    let n = u32::try_from(bytes.len())?;
    ensure!(n <= 64 * 1024 * 1024, "batch metadata too large");
    out.write_all(&n.to_le_bytes())?;
    out.write_all(&bytes)?;
    Ok(())
}
fn receive_json<T: serde::de::DeserializeOwned>(input: &mut impl Read) -> Result<T> {
    let mut n = [0; 4];
    input.read_exact(&mut n)?;
    let size = u32::from_le_bytes(n) as usize;
    ensure!(size <= 64 * 1024 * 1024, "batch metadata too large");
    let mut bytes = vec![0; size];
    input.read_exact(&mut bytes)?;
    Ok(serde_json::from_slice(&bytes)?)
}
// Fixed-width, one tensor at a time. No full-model serialization buffer.
fn send_tensor(out: &mut impl Write, t: &Tensor) -> Result<()> {
    let values = t.flatten_all()?.to_vec1::<f32>()?;
    #[cfg(target_endian = "little")]
    out.write_all(bytemuck::cast_slice(&values))?;
    #[cfg(target_endian = "big")]
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}
fn receive_tensor(input: &mut impl Read, like: &Tensor) -> Result<Tensor> {
    let mut values = vec![0f32; like.elem_count()];
    input.read_exact(bytemuck::cast_slice_mut(&mut values))?;
    #[cfg(target_endian = "big")]
    for v in &mut values {
        *v = f32::from_bits(v.to_bits().swap_bytes());
    }
    Ok(Tensor::from_vec(values, like.shape(), like.device())?)
}
fn signature(c: &Run, a: &Artifact) -> Result<String> {
    let mut id = serde_json::to_value(c)?;
    let cfg = id.as_object_mut().context("invalid run")?;
    for key in [
        "model", "dataset", "suite", "output", "device", "devices", "workers", "teacher",
    ] {
        cfg.remove(key);
    }
    let teacher = c
        .teacher
        .as_ref()
        .map(|p| Artifact::open(p))
        .transpose()?
        .map(|a| a.revision);
    Ok(digest(&serde_json::to_vec(&(
        1,
        a.revision.as_str(),
        teacher,
        id,
        super::implementation_id(),
    ))?))
}
#[derive(Serialize, Deserialize)]
struct Request<B> {
    step: usize,
    range: Range<usize>,
    batch: B,
}
#[derive(Serialize, Deserialize)]
struct Reply {
    step: usize,
    range: Range<usize>,
    loss: f64,
    tokens: usize,
}

pub fn worker(path: &Path) -> Result<()> {
    let c = Run::open(path)?;
    let a = Artifact::open(&c.model)?;
    let net = c.network(&a, &c.mode)?;
    let reference = net.frozen_base();
    let teacher = load_teacher(&c, &a, &net)?;
    let local = Replica {
        net: &net,
        reference: &reference,
        teacher: teacher.as_ref(),
        a: &a,
        c: &c,
    };
    let mut input = BufReader::new(std::io::stdin().lock());
    let mut out = BufWriter::new(std::io::stdout().lock());
    send_json(&mut out, &signature(&c, &a)?)?;
    out.flush()?;
    let mut previous = None;
    loop {
        let mut cmd = [0];
        if input.read(&mut cmd)? == 0 {
            return Ok(());
        }
        ensure!(cmd[0] == 1, "invalid worker command");
        let job: Request<Batch> = receive_json(&mut input)?;
        ensure!(
            previous.is_none_or(|step| job.step == step + 1),
            "out-of-order worker step"
        );
        previous = Some(job.step);
        for v in net.vars.values() {
            v.set(&receive_tensor(&mut input, v)?)?;
        }
        let result = local.compute(&job.batch, job.range.clone())?;
        send_json(
            &mut out,
            &Reply {
                step: job.step,
                range: job.range,
                loss: result.loss,
                tokens: result.tokens,
            },
        )?;
        for name in net.vars.keys() {
            let grad = result.gradients.get(name);
            out.write_all(&[u8::from(grad.is_some())])?;
            if let Some(g) = grad {
                send_tensor(&mut out, g)?;
            }
        }
        out.flush()?;
    }
}
struct Peer {
    child: Arc<Mutex<Child>>,
    input: BufReader<ChildStdout>,
    output: BufWriter<ChildStdin>,
    timeout: Duration,
}
impl Drop for Peer {
    fn drop(&mut self) {
        if let Ok(mut p) = self.child.lock() {
            let _ = p.kill();
            let _ = p.wait();
        }
    }
}
fn quoted(path: &Path) -> Result<String> {
    let s = path.to_str().context("SSH paths must be UTF-8")?;
    Ok(format!("'{}'", s.replace('\'', "'\"'\"'")))
}
impl Peer {
    fn start(spec: &Worker, local_path: &Path, expected: &str) -> Result<Self> {
        ensure!(spec.timeout_seconds > 0, "worker timeout must be positive");
        let run = spec.run.as_deref().unwrap_or(local_path);
        let mut cmd = if let Some(host) = &spec.host {
            ensure!(
                !host.is_empty()
                    && !host.starts_with('-')
                    && host
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._-@:[]".contains(&b)),
                "invalid SSH host"
            );
            let executable = spec.binary.as_deref().unwrap_or(Path::new("hearth"));
            let mut cmd = Command::new("ssh");
            cmd.args([
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=30",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "--",
                host,
            ]);
            cmd.arg(format!(
                "exec {} gradient-worker {}",
                quoted(executable)?,
                quoted(run)?
            ));
            cmd
        } else {
            let mut cmd = Command::new(spec.binary.clone().unwrap_or(std::env::current_exe()?));
            cmd.arg("gradient-worker").arg(run);
            cmd
        };
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("start gradient worker")?;
        let mut peer = Self {
            input: BufReader::new(child.stdout.take().unwrap()),
            output: BufWriter::new(child.stdin.take().unwrap()),
            child: Arc::new(Mutex::new(child)),
            timeout: Duration::from_secs(spec.timeout_seconds),
        };
        peer.deadline(|p| {
            let actual: String = receive_json(&mut p.input)?;
            ensure!(
                actual == expected,
                "worker base, teacher, training settings or build differs"
            );
            Ok(())
        })?;
        Ok(peer)
    }
    fn deadline<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let (tx, rx) = mpsc::channel::<()>();
        let child = self.child.clone();
        let timeout = self.timeout;
        std::thread::scope(|scope| {
            let timer = scope.spawn(move || {
                if matches!(
                    rx.recv_timeout(timeout),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    if let Ok(mut child) = child.lock() {
                        let _ = child.kill();
                    }
                    true
                } else {
                    false
                }
            });
            let res = f(self);
            drop(tx);
            ensure!(!timer.join().unwrap_or(true), "gradient worker timed out");
            res
        })
    }
    fn compute(
        &mut self,
        net: &Network,
        batch: &Batch,
        step: usize,
        range: Range<usize>,
    ) -> Result<Update> {
        self.deadline(|peer| {
            peer.output.write_all(&[1])?;
            send_json(
                &mut peer.output,
                &Request {
                    step,
                    range: range.clone(),
                    batch,
                },
            )?;
            for v in net.vars.values() {
                send_tensor(&mut peer.output, v)?;
            }
            peer.output.flush()?;
            let reply: Reply = receive_json(&mut peer.input)?;
            ensure!(
                reply.step == step && reply.range == range && reply.loss.is_finite(),
                "invalid replica response"
            );
            let mut gradients = HashMap::new();
            for (k, v) in &net.vars {
                let mut flag = [0];
                peer.input.read_exact(&mut flag)?;
                match flag[0] {
                    0 => {}
                    1 => {
                        gradients.insert(k.clone(), receive_tensor(&mut peer.input, v)?);
                    }
                    _ => anyhow::bail!("invalid tensor frame"),
                }
            }
            Ok(Update {
                gradients,
                loss: reply.loss,
                tokens: reply.tokens,
            })
        })
    }
}
#[derive(Default)]
pub(super) struct Pool(Vec<Peer>);
impl Pool {
    pub fn start(c: &Run, a: &Artifact, path: &Path) -> Result<Self> {
        if c.workers.is_empty() {
            return Ok(Self::default());
        }
        let expected = signature(c, a)?;
        let peers = c
            .workers
            .iter()
            .map(|spec| Peer::start(spec, path, &expected))
            .collect::<Result<_>>()?;
        Ok(Self(peers))
    }
    pub fn step(&mut self, local: &Replica<'_>, batch: &Batch, step: usize) -> Result<Update> {
        let n = batch.len();
        if self.0.is_empty() {
            return local.compute(batch, 0..n);
        }
        let ranks = self.0.len() + 1;
        ensure!(n >= ranks, "too few batch elements for worker count");
        let span = |i: usize| i * n / ranks..(i + 1) * n / ranks;
        std::thread::scope(|scope| {
            let tasks: Vec<_> = self
                .0
                .iter_mut()
                .enumerate()
                .map(|(i, peer)| {
                    let r = span(i + 1);
                    scope.spawn(move || peer.compute(local.net, batch, step, r))
                })
                .collect();
            let mut result = local.compute(batch, span(0))?;
            for task in tasks {
                let part = task
                    .join()
                    .map_err(|_| anyhow::anyhow!("worker transport panicked"))??;
                result.loss += part.loss;
                result.tokens += part.tokens;
                for (k, v) in part.gradients {
                    let g = if let Some(old) = result.gradients.remove(&k) {
                        old.add(&v)?
                    } else {
                        v
                    };
                    result.gradients.insert(k, g);
                }
            }
            Ok(result)
        })
    }
}
