class FedMedError(Exception):
    status_code = 500
    code = "internal_error"


class NotFoundError(FedMedError):
    status_code = 404
    code = "not_found"


class InputValidationError(FedMedError):
    status_code = 422
    code = "invalid_input"


class DataQualityError(FedMedError):
    status_code = 422
    code = "data_quality_failed"


class ConfigurationError(FedMedError):
    status_code = 500
    code = "configuration_error"


class TrainingError(FedMedError):
    status_code = 500
    code = "training_failed"


class LLMAvailabilityError(FedMedError):
    status_code = 503
    code = "llm_unavailable"


class ExperimentTrackingError(FedMedError):
    status_code = 500
    code = "experiment_tracking_failed"
