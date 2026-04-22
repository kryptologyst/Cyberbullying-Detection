"""Safety utilities for handling sensitive data and preventing PII leakage."""

import re
import hashlib
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

# Common PII patterns
EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
PHONE_PATTERN = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
IP_PATTERN = re.compile(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b')
SSN_PATTERN = re.compile(r'\b\d{3}-?\d{2}-?\d{4}\b')
CREDIT_CARD_PATTERN = re.compile(r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b')

# Common username patterns
USERNAME_PATTERN = re.compile(r'@\w+')
HASHTAG_PATTERN = re.compile(r'#\w+')

# Redaction patterns
REDACTION_PATTERNS = {
    'email': EMAIL_PATTERN,
    'phone': PHONE_PATTERN,
    'ip': IP_PATTERN,
    'ssn': SSN_PATTERN,
    'credit_card': CREDIT_CARD_PATTERN,
    'username': USERNAME_PATTERN,
    'hashtag': HASHTAG_PATTERN,
}


def redact_pii(text: str, patterns: Optional[Dict[str, re.Pattern]] = None) -> str:
    """Redact personally identifiable information from text.
    
    Args:
        text: Input text to sanitize
        patterns: Optional custom patterns to use for redaction
        
    Returns:
        Text with PII redacted
    """
    if patterns is None:
        patterns = REDACTION_PATTERNS
    
    sanitized_text = text
    
    for pii_type, pattern in patterns.items():
        if pii_type in ['email', 'phone', 'ssn', 'credit_card']:
            # Replace with generic placeholder
            sanitized_text = pattern.sub(f'[REDACTED_{pii_type.upper()}]', sanitized_text)
        elif pii_type == 'ip':
            # Hash IP addresses for consistency
            def hash_ip(match):
                ip = match.group()
                return f"[IP_{hashlib.md5(ip.encode()).hexdigest()[:8]}]"
            sanitized_text = pattern.sub(hash_ip, sanitized_text)
        elif pii_type in ['username', 'hashtag']:
            # Replace with generic placeholder
            sanitized_text = pattern.sub(f'[REDACTED_{pii_type.upper()}]', sanitized_text)
    
    return sanitized_text


def sanitize_text(text: str, max_length: int = 1000) -> str:
    """Sanitize text for safe processing and display.
    
    Args:
        text: Input text to sanitize
        max_length: Maximum length to truncate to
        
    Returns:
        Sanitized text
    """
    if not isinstance(text, str):
        text = str(text)
    
    # Remove null bytes and control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Truncate if too long
    if len(text) > max_length:
        text = text[:max_length] + "..."
        logger.warning(f"Text truncated to {max_length} characters")
    
    return text


def hash_sensitive_data(data: str, salt: Optional[str] = None) -> str:
    """Create a consistent hash of sensitive data for anonymization.
    
    Args:
        data: Sensitive data to hash
        salt: Optional salt for additional security
        
    Returns:
        Hexadecimal hash string
    """
    if salt is None:
        salt = "cyberbullying_detection_salt"
    
    combined = f"{data}{salt}"
    return hashlib.sha256(combined.encode()).hexdigest()


def validate_input(text: str) -> bool:
    """Validate input text for safe processing.
    
    Args:
        text: Text to validate
        
    Returns:
        True if text is safe to process
    """
    if not isinstance(text, str):
        return False
    
    if len(text.strip()) == 0:
        return False
    
    # Check for suspicious patterns that might indicate injection attempts
    suspicious_patterns = [
        r'<script',
        r'javascript:',
        r'data:text/html',
        r'vbscript:',
        r'onload=',
        r'onerror=',
    ]
    
    for pattern in suspicious_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            logger.warning(f"Suspicious pattern detected in input: {pattern}")
            return False
    
    return True
