class ImcError(Exception):
    pass


class InputError(ImcError):
    pass


class FormatError(ImcError):
    pass


class UnknownIdError(InputError):
    pass
