//! QUIC client/server endpoint setup and TLS configuration.

use std::{collections::HashSet, net::SocketAddr, sync::Arc};

use parking_lot::Mutex;
use quinn::{ClientConfig, Endpoint, ServerConfig};

use crate::net::{CanonicalSocketAddr, IpFamilies, error};

pub(in crate::net) type ConfirmedSelfAddresses =
    Arc<Mutex<HashSet<CanonicalSocketAddr>>>;

#[derive(Debug)]
pub(in crate::net) struct SelfConnectionTracker {
    addr: CanonicalSocketAddr,
    confirmed_self_addrs: ConfirmedSelfAddresses,
}

impl SelfConnectionTracker {
    pub(in crate::net) fn new(
        addr: CanonicalSocketAddr,
        confirmed_self_addrs: ConfirmedSelfAddresses,
    ) -> Self {
        Self {
            addr,
            confirmed_self_addrs,
        }
    }
}

/// Certificate verifier that skips normal verification and accepts any
/// certificate other than our own server certificate.
/// NOTE, such verification is vulnerable to MITM attacks, but convenient for testing.
#[derive(Debug)]
struct SkipVerificationExceptSelf {
    own_server_cert: Arc<[u8]>,
    self_connection: SelfConnectionTracker,
}

impl SkipVerificationExceptSelf {
    // Keep certificate echoes from growing this best-effort cache without bound.
    const MAX_CONFIRMED_SELF_ADDRS: usize = 64;

    fn new(
        own_server_cert: Arc<[u8]>,
        self_connection: SelfConnectionTracker,
    ) -> Arc<Self> {
        Arc::new(Self {
            own_server_cert,
            self_connection,
        })
    }
}

impl rustls::client::danger::ServerCertVerifier for SkipVerificationExceptSelf {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer,
        _intermediates: &[rustls::pki_types::CertificateDer],
        _server_name: &rustls::pki_types::ServerName,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error>
    {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &rustls::crypto::ring::default_provider()
                .signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error>
    {
        let signature_valid = rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &rustls::crypto::ring::default_provider()
                .signature_verification_algorithms,
        )?;
        if cert.as_ref() == self.own_server_cert.as_ref() {
            let addr = self.self_connection.addr;
            let mut self_addresses =
                self.self_connection.confirmed_self_addrs.lock();
            if self_addresses.len() < Self::MAX_CONFIRMED_SELF_ADDRS {
                let _inserted: bool = self_addresses.insert(addr);
            }
            tracing::debug!("refusing self-connection");
            return Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::ApplicationVerificationFailure,
            ));
        }
        Ok(signature_valid)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        rustls::crypto::ring::default_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

pub(in crate::net) fn configure_client(
    own_server_cert: Arc<[u8]>,
    self_connection: SelfConnectionTracker,
) -> Result<ClientConfig, error::ConfigureClient> {
    let crypto_provider = Arc::new(rustls::crypto::ring::default_provider());
    let crypto = rustls::ClientConfig::builder_with_provider(crypto_provider)
        .with_safe_default_protocol_versions()
        .map_err(error::configure_client::Inner::Rustls)?
        .dangerous()
        .with_custom_certificate_verifier(SkipVerificationExceptSelf::new(
            own_server_cert,
            self_connection,
        ))
        .with_no_client_auth();
    let client_config =
        quinn::crypto::rustls::QuicClientConfig::try_from(crypto)?;
    Ok(ClientConfig::new(Arc::new(client_config)))
}

struct ServerTlsConfig {
    cert_der: Vec<u8>,
    config: ServerConfig,
}

/// Returns default server configuration along with its certificate.
fn configure_server(
    mut server_names: HashSet<String>,
) -> Result<ServerTlsConfig, error::Error> {
    server_names.insert("localhost".to_owned());
    let server_names = Vec::from_iter(server_names);
    let cert_key = rcgen::generate_simple_self_signed(server_names)?;
    let keypair_der = cert_key.key_pair.serialize_der();
    let priv_key = rustls::pki_types::PrivateKeyDer::Pkcs8(keypair_der.into());
    let cert_der = cert_key.cert.der().to_vec();
    let cert_chain = vec![cert_key.cert.into()];

    let mut config = ServerConfig::with_single_cert(cert_chain, priv_key)?;
    let transport_config = Arc::get_mut(&mut config.transport).unwrap();
    transport_config.max_concurrent_uni_streams(1_u8.into());

    Ok(ServerTlsConfig { cert_der, config })
}

pub(in crate::net) struct BoundServerEndpoint {
    pub endpoint: Endpoint,
    pub ip_families: IpFamilies,
    pub server_cert_der: Arc<[u8]>,
}

pub(in crate::net) fn bind_server_endpoint(
    bind_addr: SocketAddr,
    server_names: HashSet<String>,
) -> Result<BoundServerEndpoint, error::Error> {
    let ServerTlsConfig { cert_der, config } = configure_server(server_names)?;
    let cert_der: Arc<[u8]> = Arc::from(cert_der);
    tracing::info!("creating server endpoint: binding to {bind_addr}");
    let socket =
        std::net::UdpSocket::bind(bind_addr).map_err(error::Error::Quinn)?;
    let local_addr = socket.local_addr().map_err(error::Error::Quinn)?;
    let ip_families = match local_addr {
        SocketAddr::V4(_) => IpFamilies::Ipv4Only,
        SocketAddr::V6(v6) => {
            if v6.ip().is_unspecified()
                && !socket2::SockRef::from(&socket)
                    .only_v6()
                    .map_err(error::Error::Quinn)?
            {
                IpFamilies::DualStack
            } else {
                IpFamilies::Ipv6Only
            }
        }
    };
    let runtime = quinn::default_runtime().ok_or_else(|| {
        error::Error::Quinn(std::io::Error::other("no async runtime found"))
    })?;
    let endpoint = Endpoint::new(
        quinn::EndpointConfig::default(),
        Some(config),
        socket,
        runtime,
    )
    .map_err(error::Error::Quinn)?;
    Ok(BoundServerEndpoint {
        endpoint,
        ip_families,
        server_cert_der: cert_der,
    })
}
