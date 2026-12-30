//! Test following the enforcer over TLS and under a URL path: an `https`
//! mainchain gRPC URL with a path, verified against a CA the node is
//! configured to trust. Also without the gRPC health service, like public
//! enforcer endpoints that expose only the CUSF services.

use std::{net::SocketAddr, path::Path, sync::Arc, time::Duration};

use bip300301_enforcer_integration_tests::{
    integration_test::{activate_sidechain, fund_enforcer, propose_sidechain},
    setup::{
        Mode, Network, PreSetup as EnforcerPreSetup,
        SetupOpts as EnforcerSetupOpts, Sidechain as _,
    },
    util::{AbortOnDrop, AsyncTrial, TestFailureCollector, TestFileRegistry},
};
use futures::{
    FutureExt as _, StreamExt as _, channel::mpsc, future::BoxFuture,
};
use http_body_util::{BodyExt as _, Empty, combinators::BoxBody};
use hyper::{Request, Response, StatusCode, body::Incoming};
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::{TokioExecutor, TokioIo},
};
use reserve_port::ReservedPort;
use thunder_app_rpc_api::node::{PrivateRpcClient as _, RpcClient as _};
use tokio::time::sleep;
use tokio_rustls::{TlsAcceptor, rustls};
use tracing::Instrument as _;

use crate::{
    setup::{Init, MainchainTls, PostSetup},
    util::{BinPaths, ThunderApp},
};

/// A fresh CA (returned as PEM), and a TLS acceptor serving a certificate for
/// `localhost` signed by it, over HTTP/2 only
fn test_pki() -> anyhow::Result<(String, TlsAcceptor)> {
    let ca_key = rcgen::KeyPair::generate()?;
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new())?;
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let ca_cert = ca_params.self_signed(&ca_key)?;
    let key = rcgen::KeyPair::generate()?;
    let cert = rcgen::CertificateParams::new(vec!["localhost".to_owned()])?
        .signed_by(&key, &ca_cert, &ca_key)?;
    let mut config = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()?
    .with_no_client_auth()
    .with_single_cert(
        vec![cert.der().clone()],
        rustls::pki_types::PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
    )?;
    config.alpn_protocols = vec![b"h2".to_vec()];
    Ok((ca_cert.pem(), TlsAcceptor::from(Arc::new(config))))
}

/// The proxy serves the enforcer under this path
const PATH_PREFIX: &str = "/enforcer";
/// ... and only its CUSF services, not the gRPC health service, under this one
const CUSF_ONLY_PREFIX: &str = "/cusf-only";

type ProxyBody = BoxBody<hyper::body::Bytes, hyper::Error>;

/// Forwards a request under [`PATH_PREFIX`], or a CUSF request under
/// [`CUSF_ONLY_PREFIX`], to `upstream` over h2c, without the prefix.
/// Anything else is a 404.
async fn forward(
    client: Client<HttpConnector, Incoming>,
    upstream: SocketAddr,
    mut request: Request<Incoming>,
) -> Result<Response<ProxyBody>, hyper_util::client::legacy::Error> {
    let path = request
        .uri()
        .path_and_query()
        .map_or("/", |path| path.as_str());
    let upstream_path = match path.strip_prefix(CUSF_ONLY_PREFIX) {
        Some(path) => path.starts_with("/cusf.").then_some(path),
        None => path.strip_prefix(PATH_PREFIX),
    };
    let Some(path) = upstream_path.map(str::to_owned) else {
        let empty = Empty::new().map_err(|never| match never {}).boxed();
        let mut response = Response::new(empty);
        *response.status_mut() = StatusCode::NOT_FOUND;
        return Ok(response);
    };
    *request.uri_mut() = format!("http://{upstream}{path}")
        .parse()
        .expect("upstream address and request path make a valid URI");
    Ok(client.request(request).await?.map(|body| body.boxed()))
}

/// Terminates TLS (HTTP/2 only) and serves the enforcer at `upstream` under
/// [`PATH_PREFIX`], like a reverse proxy in front of a remote enforcer
async fn spawn_tls_proxy(
    acceptor: TlsAcceptor,
    upstream: SocketAddr,
) -> anyhow::Result<(u16, AbortOnDrop<()>)> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let client = Client::builder(TokioExecutor::new())
        .http2_only(true)
        .build_http();
    let task = tokio::spawn(async move {
        while let Ok((inbound, _)) = listener.accept().await {
            let (acceptor, client) = (acceptor.clone(), client.clone());
            tokio::spawn(async move {
                let Ok(inbound) = acceptor.accept(inbound).await else {
                    return;
                };
                let service = hyper::service::service_fn(move |request| {
                    forward(client.clone(), upstream, request)
                });
                let _res = hyper::server::conn::http2::Builder::new(
                    TokioExecutor::new(),
                )
                .serve_connection(TokioIo::new(inbound), service)
                .await;
            });
        }
    });
    Ok((port, task.into()))
}

/// Starts a node that must exit at startup, with an error containing
/// `expected`, ie. for that reason and not another one
async fn expect_startup_failure(
    bin_paths: &BinPaths,
    data_dir: &Path,
    mainchain_grpc_url: String,
    mainchain_grpc_ca_cert: Option<&Path>,
    expected: &str,
) -> anyhow::Result<()> {
    std::fs::create_dir(data_dir)?;
    let (net, rpc) = (ReservedPort::random()?, ReservedPort::random()?);
    let thunder_app = ThunderApp {
        path: bin_paths.thunder()?.clone(),
        data_dir: data_dir.to_owned(),
        log_level: Some(tracing::Level::DEBUG),
        mainchain_grpc_url,
        mainchain_grpc_ca_cert: mainchain_grpc_ca_cert.map(Path::to_owned),
        net_port: net.port(),
        network: thunder::types::Network::Regtest,
        rpc_port: rpc.port(),
    };
    let (exit_tx, exit_rx) = futures::channel::oneshot::channel();
    let _task = thunder_app.spawn_command_with_args::<String, String, _, _, _>(
        [],
        [],
        move |err| {
            let _send: Result<(), _> = exit_tx.send(err);
        },
    );
    let err = tokio::time::timeout(Duration::from_secs(60), exit_rx)
        .await
        .map_err(|_| {
            anyhow::anyhow!("node started; expected `{expected}`")
        })??;
    anyhow::ensure!(
        format!("{err:#}").contains(expected),
        "node exited, but not with `{expected}`: {err:#}"
    );
    Ok(())
}

async fn mainchain_tls_task(
    bin_paths: BinPaths,
    res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
) -> anyhow::Result<()> {
    let setup_opts: EnforcerSetupOpts = Default::default();
    let mut enforcer_post_setup =
        EnforcerPreSetup::new(&bin_paths.others, Network::Regtest)?
            .setup(Mode::Mempool, setup_opts, res_tx.clone())
            .await?;
    let () = propose_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = activate_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = fund_enforcer::<PostSetup>(&mut enforcer_post_setup).await?;
    let enforcer_port = enforcer_post_setup
        .reserved_ports
        .enforcer_serve_grpc
        .port();
    let base_dir = enforcer_post_setup.directories.base_dir.path().to_owned();
    let (ca_cert_pem, acceptor) = test_pki()?;
    let ca_cert = base_dir.join("mainchain-ca.pem");
    std::fs::write(&ca_cert, ca_cert_pem)?;
    let (proxy_port, _proxy) = spawn_tls_proxy(
        acceptor,
        SocketAddr::from(([127, 0, 0, 1], enforcer_port)),
    )
    .await?;
    let url = format!("https://localhost:{proxy_port}{PATH_PREFIX}");
    {
        let not_valid_for_name = {
            let expected = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
            let presented =
                rustls::pki_types::ServerName::try_from("localhost")?;
            rustls::Error::InvalidCertificate(
                rustls::CertificateError::NotValidForNameContext {
                    expected: expected.into(),
                    presented: vec![format!("{presented:?}")],
                },
            )
        };
    }
    let () = expect_startup_failure(
        &bin_paths,
        &base_dir.join("thunder-untrusting"),
        url.clone(),
        None,
        "UnknownIssuer",
    )
    .await?;
    // The certificate is for `localhost`
    {
        let not_valid_for_name = {
            let expected = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
            let presented =
                rustls::pki_types::ServerName::try_from("localhost")?;
            rustls::Error::InvalidCertificate(
                rustls::CertificateError::NotValidForNameContext {
                    expected: expected.into(),
                    presented: vec![format!("{presented:?}")],
                },
            )
        };
        let () = expect_startup_failure(
            &bin_paths,
            &base_dir.join("thunder-wrong-name"),
            format!("https://127.0.0.1:{proxy_port}{PATH_PREFIX}"),
            Some(&ca_cert),
            &not_valid_for_name.to_string(),
        )
        .await?;
    }
    let () = expect_startup_failure(
        &bin_paths,
        &base_dir.join("thunder-plain"),
        format!("http://127.0.0.1:{enforcer_port}"),
        Some(&ca_cert),
        "needs an https",
    )
    .await?;

    // The node must keep the URL's path
    let () = expect_startup_failure(
        &bin_paths,
        &base_dir.join("thunder-no-path"),
        format!("https://localhost:{proxy_port}"),
        Some(&ca_cert),
        "404",
    )
    .await?;

    tracing::info!("Following the enforcer over TLS, under a path");
    let sidechain = PostSetup::setup(
        Init {
            mainchain_tls: Some(MainchainTls { url, ca_cert }),
            ..Init::new(bin_paths.thunder()?.clone())
        },
        &enforcer_post_setup,
        res_tx.clone(),
    )
    .await?;
    // BMM needs the mainchain tip and block events over the TLS connection
    let () = sidechain.bmm(&mut enforcer_post_setup, 2).await?;
    anyhow::ensure!(sidechain.rpc_client.getblockcount().await? == 2);

    tracing::info!("Following the enforcer without its health service");
    // A watch-only node only needs the validator service. It can only accept
    // the blocks it syncs once it has checked them against the mainchain.
    let watcher = PostSetup::setup(
        Init {
            data_dir_suffix: Some("watcher".to_owned()),
            mainchain_tls: Some(MainchainTls {
                url: format!(
                    "https://localhost:{proxy_port}{CUSF_ONLY_PREFIX}"
                ),
                ca_cert: base_dir.join("mainchain-ca.pem"),
            }),
            ..Init::new(bin_paths.thunder()?.clone())
        },
        &enforcer_post_setup,
        res_tx,
    )
    .await?;
    let () = watcher
        .rpc_client
        .connect_peer(sidechain.net_addr().into())
        .await?;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    while watcher.rpc_client.getblockcount().await? < 2 {
        anyhow::ensure!(
            tokio::time::Instant::now() < deadline,
            "watcher didn't sync the sidechain"
        );
        sleep(Duration::from_millis(500)).await;
    }
    drop(watcher);

    drop(sidechain);
    drop(enforcer_post_setup.tasks);
    // Wait for tasks to die
    sleep(Duration::from_secs(1)).await;
    enforcer_post_setup.directories.base_dir.cleanup()?;
    Ok(())
}

async fn mainchain_tls(bin_paths: BinPaths) -> anyhow::Result<()> {
    let (res_tx, mut res_rx) = mpsc::unbounded();
    let _test_task: AbortOnDrop<()> = tokio::task::spawn({
        let res_tx = res_tx.clone();
        async move {
            let res = mainchain_tls_task(bin_paths, res_tx.clone()).await;
            let _send_err: Result<(), _> = res_tx.unbounded_send(res);
        }
        .in_current_span()
    })
    .into();
    res_rx.next().await.ok_or_else(|| {
        anyhow::anyhow!("Unexpected end of test task result stream")
    })?
}

pub fn mainchain_tls_trial(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> AsyncTrial<BoxFuture<'static, anyhow::Result<()>>> {
    AsyncTrial::new(
        "mainchain_tls",
        mainchain_tls(bin_paths).boxed(),
        file_registry,
        failure_collector,
    )
}
