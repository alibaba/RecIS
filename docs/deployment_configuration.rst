Deployment configuration
========================

Monitoring
----------

Device discovery does not include a model-specific peak-throughput table.
The peak query returns ``None``, matching the existing default for an
unspecified ``tflops_peak``. FLOPS counting remains available, while MFU is
unavailable unless the caller supplies the existing ``tflops_peak`` option.

Storage access
--------------

Provide ``end_point``/``tunnel_endpoint`` in the caller configuration or set
``ODPS_ENDPOINT``/``ODPS_TUNNEL_ENDPOINT``. ``access_mode`` (or
``RECIS_ODPS_ACCESS_MODE``) selects ``direct`` or ``tunnel``. Direct access
requires an endpoint and enables table creation by default. Tunnel access
requires a tunnel endpoint and disables table creation by default. The
``create_table`` boolean can override this policy. Missing required settings
raise an error before a request is attempted.

Deployments that need the optional storage configuration synchronizer can
provide ``COLUMN_IO_NUWA_COMMAND`` as a JSON array of executable and arguments.
The command is not run through a shell. Without this setting no synchronizer
is started. Keep real endpoints and deployment identifiers outside this repo.

Storage integration tests read locations from ``LAKE_STORAGE``,
``LAKE_PROJECT`` and ``LAKE_TABLE``. The checkpoint conversion example reads
``RECIS_SOURCE_CHECKPOINT``. No production location is provided as a default.
