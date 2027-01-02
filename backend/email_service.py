
import smtplib
from email.message import EmailMessage

from config import (
    MAIL_USERNAME,
    MAIL_PASSWORD,
    MAIL_FROM,
    MAIL_PORT,
    MAIL_SERVER,
    MAIL_STARTTLS,
    MAIL_SSL_TLS,
)


def send_password_reset_email(to_email: str, reset_url: str) -> bool:
    """
    Send a password-reset email to the user.

    Args:
        to_email: Recipient's email address.
        reset_url: Secure password-reset link.

    Returns:
        True if email is sent successfully.
    """

    if not MAIL_USERNAME or not MAIL_PASSWORD or not MAIL_FROM:
        raise ValueError("Email configuration is incomplete in .env")

    message = EmailMessage()

    message["Subject"] = "VisualFind - Reset Your Password"
    message["From"] = MAIL_FROM
    message["To"] = to_email

    message.set_content(
        f"""
Hello,

We received a request to reset your VisualFind account password.

Click the link below to create a new password:

{reset_url}

If you did not request a password reset, you can safely ignore this email.

For security reasons, this link will expire.

Regards,
VisualFind Team
"""
    )

    try:
        if MAIL_SSL_TLS:
            with smtplib.SMTP_SSL(MAIL_SERVER, MAIL_PORT) as server:
                server.login(MAIL_USERNAME, MAIL_PASSWORD)
                server.send_message(message)

        else:
            with smtplib.SMTP(MAIL_SERVER, MAIL_PORT) as server:
                server.ehlo()

                if MAIL_STARTTLS:
                    server.starttls()
                    server.ehlo()

                server.login(MAIL_USERNAME, MAIL_PASSWORD)
                server.send_message(message)

        return True

    except Exception as error:
        print(f"Email sending failed: {error}")
        raise
