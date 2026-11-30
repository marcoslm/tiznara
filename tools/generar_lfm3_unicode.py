"""Extrae las categorías que usa lfm2 de unicode-data.cpp de llama.cpp 17152752."""
import argparse
import hashlib
from pathlib import Path
import re

SOURCE_HASH = '5c80b44db0958e673a1940e2a602a5eea2725916ff67bbaeb48ecc7634f84f29'


def generate(source):
    raw = source.read_bytes()
    # El checkout puede convertir LF a CRLF.
    lf = raw.replace(b'\r\n', b'\n')
    variants = (raw, lf, lf.replace(b'\n', b'\r\n'))
    if all(hashlib.sha256(data).hexdigest() != SOURCE_HASH for data in variants):
        raise ValueError('Tabla Unicode distinta de llama.cpp 17152752')
    text = raw.decode('utf-8')
    section = text.split('unicode_ranges_flags = {', 1)[1].split('};', 1)[0]
    ranges = []
    for start, flags in re.findall(r'\{0x([0-9a-fA-F]+), 0x([0-9a-fA-F]+)\}', section):
        flag = int(flags, 16)
        kind = 1 if flag & 4 else 2 if flag & 2 else 0
        if not ranges or ranges[-1][1] != kind:
            ranges.append((int(start, 16), kind))
    white = text.split('unicode_set_whitespace = {', 1)[1].split('};', 1)[0]
    points = [int(value, 16) for value in re.findall(r'0x([0-9a-fA-F]+)', white)]
    encoded = ''.join(f'{start:06X}{kind}' for start, kind in ranges)
    chunks = '\n'.join(f'        packed = packed & "{encoded[i:i+140]}"' for i in range(0, len(encoded), 140))
    literals = ', '.join(f'&H{point:X}&' for point in points)
    return f'''Module Lfm3Unicode

    ' Tabla derivada de unicode-data.cpp de llama.cpp (17152752, MIT).
    ' Genera con tools/generar_lfm3_unicode.py. Solo conserva categorías L y N.
    Private Starts() As Long
    Private Kinds() As Byte
    Private Ready As Boolean
    Public Const Lfm3Letter As Long = 1
    Public Const Lfm3Number As Long = 2
    Public Const Lfm3Space As Long = 3

    Public Function Lfm3UnicodeKind(ByVal point As Long) As Long
        Select Case point
            Case {literals}
                Return Lfm3Space
        End Select
        If Not Ready Then InitLfm3Unicode
        Dim lo As Long, hi As Long = UBound(Starts)
        Do While lo < hi
            Dim mid As Long = (lo + hi + 1) \\ 2
            If point >= Starts(mid) Then
                lo = mid
            Else
                hi = mid - 1
            End If
        Loop
        Return Kinds(lo)
    End Function

    Private Sub InitLfm3Unicode()
        Dim packed As String
{chunks}
        ReDim Starts(0 To Len(packed) \\ 7 - 1), Kinds(0 To Len(packed) \\ 7 - 1)
        Dim i As Long
        For i = 0 To UBound(Starts)
            Starts(i) = CLng("&H" & Mid$(packed, 1 + 7 * i, 6))
            Kinds(i) = CByte(AscW(Mid$(packed, 7 + 7 * i, 1)) - 48)
        Next
        Ready = True
    End Sub

End Module
'''


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('unicode_data', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    with args.output.open('x', encoding='utf-8', newline='\n') as target:
        target.write(generate(args.unicode_data))
