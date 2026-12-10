use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
    thread::{self, JoinHandle},
    time::Duration,
};

pub struct TempDir(pub PathBuf);
impl TempDir {
    pub fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "dekide-test-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
pub struct Request {
    pub line: String,
    pub headers: BTreeMap<String, String>,
    pub body: Value,
}
pub fn mock(replies: Vec<(u16, &str, Value)>) -> (String, JoinHandle<Vec<Request>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let url = format!("http://{}/decide", listener.local_addr().unwrap());
    let replies: Vec<_> = replies
        .into_iter()
        .map(|(s, h, v)| (s, h.to_owned(), v.to_string()))
        .collect();
    let worker = thread::spawn(move || {
        replies.into_iter().map(|(status,headers,reply)| {
            let (mut socket,_) = listener.accept().unwrap();
            socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut reader = BufReader::new(&socket);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let mut received = BTreeMap::new();
            loop {
                let mut header = String::new();
                assert!(reader.read_line(&mut header).unwrap() > 0);
                if header == "\r\n" { break; }
                let (k,v) = header.split_once(':').unwrap();
                received.insert(k.to_ascii_lowercase(),v.trim().to_owned());
            }
            let mut bytes = vec![0; received["content-length"].parse().unwrap()];
            reader.read_exact(&mut bytes).unwrap();
            write!(socket,"HTTP/1.1 {status} Response\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n{reply}",reply.len()).unwrap();
            Request { line, headers:received, body:serde_json::from_slice(&bytes).unwrap() }
        }).collect()
    });
    (url, worker)
}
