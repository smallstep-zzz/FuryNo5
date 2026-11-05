//! Optional event scheduler, not a functional NPU emulator. No dependencies.
use std::io::{self, Read};

#[derive(Clone, Debug)]
struct Task {
    duration: f64,
    priority: f64,
    deps: Vec<usize>,
    demands: Vec<(usize, usize)>,
}

fn schedule(tasks: &[Task], capacities: &[usize]) -> Result<Vec<(f64, f64)>, String> {
    let n = tasks.len();
    if n == 0 || n > 2000 || capacities.is_empty() || capacities.len() > 20000 {
        return Err("size limit".into());
    }
    if capacities.iter().any(|x| *x == 0) {
        return Err("zero capacity".into());
    }
    for (i, task) in tasks.iter().enumerate() {
        if !task.duration.is_finite() || task.duration <= 0.0 || !task.priority.is_finite() {
            return Err("invalid duration/priority".into());
        }
        if task.deps.iter().any(|d| *d >= n || *d == i) {
            return Err("invalid dependency".into());
        }
        let mut seen = std::collections::HashSet::new();
        for (r, count) in &task.demands {
            if *r >= capacities.len() || *count == 0 || *count > capacities[*r] || !seen.insert(*r) {
                return Err("invalid resource demand".into());
            }
        }
    }
    let mut available = capacities.to_vec();
    let mut state = vec![0u8; n]; // pending, running, complete
    let mut events = vec![(0.0, 0.0); n];
    let mut now = 0.0;
    let mut complete = 0;
    while complete < n {
        let mut ready: Vec<usize> = (0..n)
            .filter(|i| state[*i] == 0 && tasks[*i].deps.iter().all(|d| state[*d] == 2))
            .collect();
        ready.sort_by(|a, b| tasks[*b].priority.total_cmp(&tasks[*a].priority).then(a.cmp(b)));
        for i in ready {
            if tasks[i].demands.iter().all(|(r, count)| available[*r] >= *count) {
                let end = now + tasks[i].duration;
                if !end.is_finite() || end <= now {
                    return Err("time overflow or resolution loss".into());
                }
                for (r, count) in &tasks[i].demands {
                    available[*r] -= count;
                }
                events[i] = (now, end);
                state[i] = 1;
            }
        }
        now = (0..n).filter(|i| state[*i] == 1).map(|i| events[i].1)
            .min_by(f64::total_cmp).ok_or("cycle or scheduler deadlock")?;
        for i in 0..n {
            if state[i] == 1 && events[i].1 == now {
                state[i] = 2;
                complete += 1;
                for (r, count) in &tasks[i].demands {
                    available[*r] += count;
                }
            }
        }
    }
    Ok(events)
}

fn parse(text: &str) -> Result<(Vec<Task>, Vec<usize>), String> {
    let mut lines = text.lines();
    if lines.next() != Some("TPLM1") {
        return Err("unsupported protocol".into());
    }
    let r: usize = lines.next().ok_or("missing resource count")?.parse().map_err(|_| "bad count")?;
    if r == 0 || r > 20000 {
        return Err("resource count limit".into());
    }
    let caps = lines.next().ok_or("missing capacities")?.split(',')
        .map(|s| s.parse::<usize>().map_err(|_| "bad capacity".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    if caps.len() != r {
        return Err("capacity count mismatch".into());
    }
    let n: usize = lines.next().ok_or("missing task count")?.parse().map_err(|_| "bad task count")?;
    if n == 0 || n > 2000 {
        return Err("task count limit".into());
    }
    let mut tasks = Vec::with_capacity(n);
    for _ in 0..n {
        let cells: Vec<_> = lines.next().ok_or("missing task")?.split('\t').collect();
        if cells.len() != 4 {
            return Err("task field count".into());
        }
        let duration = cells[0].parse().map_err(|_| "bad duration")?;
        let priority = cells[1].parse().map_err(|_| "bad priority")?;
        let deps = if cells[2] == "-" { Vec::new() } else {
            cells[2].split(',').map(|x| x.parse::<usize>().map_err(|_| "bad dependency".to_string()))
                .collect::<Result<Vec<_>, _>>()?
        };
        let demands = if cells[3] == "-" { Vec::new() } else {
            cells[3].split(',').map(|cell| {
                let (a, b) = cell.split_once(':').ok_or("bad demand")?;
                Ok((a.parse::<usize>().map_err(|_| "bad resource")?,
                    b.parse::<usize>().map_err(|_| "bad demand count")?))
            }).collect::<Result<Vec<_>, String>>()?
        };
        tasks.push(Task { duration, priority, deps, demands });
    }
    if lines.any(|x| !x.is_empty()) {
        return Err("unexpected trailing content".into());
    }
    Ok((tasks, caps))
}

fn run() -> Result<(), String> {
    let mut text = String::new();
    io::stdin().take(16 * 1024 * 1024 + 1).read_to_string(&mut text).map_err(|e| e.to_string())?;
    if text.len() > 16 * 1024 * 1024 {
        return Err("input exceeds 16 MiB".into());
    }
    let (tasks, capacities) = parse(&text)?;
    for (i, (start, end)) in schedule(&tasks, &capacities)?.iter().enumerate() {
        println!("{} {:.17} {:.17}", i, start, end);
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("TPLMachine: {}", error);
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn task(duration: f64, resource: usize, deps: Vec<usize>) -> Task {
        Task { duration, priority: 0.0, deps, demands: vec![(resource, 1)] }
    }
    #[test]
    fn independent_overlap() {
        let result = schedule(&[task(10.0, 0, vec![]), task(20.0, 1, vec![])], &[1, 1]).unwrap();
        assert_eq!(result, vec![(0.0, 10.0), (0.0, 20.0)]);
    }
    #[test]
    fn shared_resource_serializes() {
        let result = schedule(&[task(10.0, 0, vec![]), task(20.0, 0, vec![])], &[1]).unwrap();
        assert_eq!(result, vec![(0.0, 10.0), (10.0, 30.0)]);
    }
    #[test]
    fn dependencies_and_cycles() {
        assert_eq!(schedule(&[task(10.0, 0, vec![]), task(20.0, 1, vec![0])], &[1, 1]).unwrap()[1].0, 10.0);
        assert!(schedule(&[task(10.0, 0, vec![1]), task(20.0, 1, vec![0])], &[1, 1]).is_err());
    }
    #[test]
    fn rejects_bad_inputs() {
        assert!(parse("WRONG\n").is_err());
        assert!(schedule(&[task(f64::NAN, 0, vec![])], &[1]).is_err());
        assert!(schedule(&[task(1.0, 7, vec![])], &[1]).is_err());
    }
    #[test]
    fn capacity_two() {
        let r = schedule(&[task(10.0, 0, vec![]), task(20.0, 0, vec![]), task(5.0, 0, vec![])], &[2]).unwrap();
        assert_eq!(r[2], (10.0, 15.0));
    }
}
