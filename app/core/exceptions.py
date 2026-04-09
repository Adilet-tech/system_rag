class AppError(Exception):
    status_code = 500

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class BadRequestError(AppError):
    status_code = 400


class ExternalServiceError(AppError):
    status_code = 503


class NotFoundError(AppError):
    status_code = 404


class UnsupportedFileTypeError(BadRequestError):
    pass


class EmptyDocumentError(BadRequestError):
    pass


class DocumentParsingError(BadRequestError):
    pass
