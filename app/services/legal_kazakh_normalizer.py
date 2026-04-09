"""
Legal Kazakh language normalizer.
Cleans up LLM hallucinations and improves legal writing quality.
"""

import re
from typing import Optional


class LegalKazakhNormalizer:
    """
    Post-generation normalizer for legal Kazakh answers.
    Fixes common hallucinations and improves language quality.
    """

    # Common hallucinations to fix
    REPLACEMENTS = {
        # Unnatural phrases
        r"толықтыра үлгеніне көзі жетті": "толықтырады",
        r"толықтыра үлгеніне": "толықтырады",
        r"(['\"]\w+['\"])\s+деп\s+айтуға\s+болады": r"\1",
        # Wrong legal terminology
        r"Табыс\s*:\s*": "",  # Remove weird "Табыс:" marker
        r"орыс тіліндің дәлелденген": "орыс тілінің ресми",
        # Awkward constructions
        r"дәлелденген тілдерді пайдалануға қатысты": "тілдерінің қолданылуына",
        # Over-complex sentences - simplify
        r"Әркімнің ана тілі мен төл мәдениетін пайдалануға, қарым-қатынас, тәрбие, оқу және шығармашылық тілін еркін таңдап алуға құқығы бар": "Әркімнің ана тілін пайдалануға құқығы бар",
        # Fix "бір-бірімен" awkwardness
        r"бір-бірімен\s+\"([^\"]+)\"": r"\1",
        r"бір-бірімен\s+([^\s]+)\s+деп": r"\1",
    }

    # Patterns to improve
    IMPROVE_PATTERNS = {
        # Normalize conclusion patterns
        r"Нормалар\s+(.+?)\s+деп\s+айтуға\s+болады": r"Нормалар \1",
        r"Нормалар\s+(.+?)\s+тіктігіне\s+көзі\s+жетті": r"Нормалар \1",
        # Clean up "бір-біріне" patterns
        r"бір-бірімен\s+(.+?)\s+деп\s+байланысады": r"бір-біріне \1",
    }

    @staticmethod
    def normalize(text: str) -> str:
        """
        Apply normalization transformations.
        """
        result = text

        # Apply direct replacements
        for pattern, replacement in LegalKazakhNormalizer.REPLACEMENTS.items():
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)

        # Apply improvement patterns
        for pattern, replacement in LegalKazakhNormalizer.IMPROVE_PATTERNS.items():
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)

        # Clean up double spaces (but preserve newlines)
        result = re.sub(r"[ \t]+", " ", result)

        # Ensure proper section formatting
        result = LegalKazakhNormalizer._format_sections(result)

        return result.strip()

    @staticmethod
    def _format_sections(text: str) -> str:
        """
        Ensure sections are properly formatted.
        """
        lines = text.split("\n")
        formatted = []

        for line in lines:
            line = line.strip()

            # Ensure conclusion is explicit
            if "ҚОРЫТЫНДЫ" in line.upper() or "Қорытынды" in line:
                # Make sure next line has explicit verdict
                formatted.append(line)
            else:
                formatted.append(line)

        return "\n".join(formatted)

    @staticmethod
    def fix_conclusion(text: str) -> str:
        """
        Ensure conclusion block has explicit verdict.
        """
        # Find conclusion section
        if "ҚОРЫТЫНДЫ" not in text.upper():
            return text

        lines = text.split("\n")
        conclusion_idx = -1

        for i, line in enumerate(lines):
            if "ҚОРЫТЫНДЫ" in line.upper():
                conclusion_idx = i
                break

        if conclusion_idx == -1:
            return text

        # Check if conclusion has verdict
        conclusion_text = "\n".join(lines[conclusion_idx:])

        has_verdict = any(
            word in conclusion_text.lower()
            for word in [
                "толықтыра",
                "қайшы емес",
                "қайшы",
                "дәлел жеткіліксіз",
            ]
        )

        if not has_verdict:
            # Try to extract implicit verdict and make it explicit
            if "толықтыр" in conclusion_text.lower():
                # Add explicit verdict line
                lines.insert(conclusion_idx + 1, "Нормалар: ТОЛЫҚТЫРА")
            elif "қайшы" in conclusion_text.lower():
                lines.insert(conclusion_idx + 1, "Нормалар: ҚАЙШЫ")

        return "\n".join(lines)


# Test/demo
if __name__ == "__main__":
    test_text = """
    Бірінші норма:
    - Қай бап: 7-бап
    - Норманың мазмұны: "Қазақстан Республикасындағы мемлекеттік тіл - қазақ тілі."
    
    Екінші норма:
    - Қай бап: 19-бап
    - Норманың мазмұны: "Әркімнің ана тілі мен төл мәдениетін пайдалануға, қарым-қатынас, тәрбие, оқу және шығармашылық тілін еркін таңдап алуға құқығы бар."
    
    Нормалардың өзара байланысы:
    - Бұл нормалар бір-бірімен "толықтыра үлгеніне көзі жетті" деп айтуға болады. Табыс: орыс тілінің ресми түрде қолдануы және әркімнің ана тілі пайдалануға құқығы.
    
    Беріп отырған нормалар бір-бірімен толықтыра үлгеніне көзі жетті, сондай-ақ олар дәлелденген тілдерді пайдалануға қатысты.
    """

    normalized = LegalKazakhNormalizer.normalize(test_text)
    print("ORIGINAL:")
    print(test_text)
    print("\n\nNORMALIZED:")
    print(normalized)
