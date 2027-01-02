
from datetime import datetime, timezone
from urllib.parse import urlencode

import jwt

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response,
    status,
    Cookie
)

from sqlalchemy.orm import Session

from database.connection import get_db
from auth.models import User, PasswordResetToken
from auth.schemas import (
    UserRegister,
    UserLogin,
    UserResponse,
    ForgotPasswordRequest,
    ResetPasswordRequest
)

from auth.security import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token
)

from password_reset import (
    generate_reset_token,
    hash_reset_token,
    is_reset_token_valid
)

from email_service import send_password_reset_email


router = APIRouter(prefix="/api/auth", tags=["Authentication"])

COOKIE_NAME = "access_token"

# React frontend URL
FRONTEND_URL = "http://localhost:5173"


# Get currently authenticated user
def get_current_user(
    access_token: str | None = Cookie(default=None),
    db: Session = Depends(get_db)
):

    if not access_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated"
        )

    try:
        payload = decode_access_token(access_token)
        email = payload.get("sub")

        if not email:
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication token"
            )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token"
        )

    user = db.query(User).filter(User.email == email).first()

    if not user or not user.is_active:
        raise HTTPException(
            status_code=401,
            detail="User not found or inactive"
        )

    return user


# 1. User registration
@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED
)
def register_user(
    user_data: UserRegister,
    db: Session = Depends(get_db)
):

    email = str(user_data.email).lower()

    existing_user = db.query(User).filter(
        User.email == email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )

    new_user = User(
        full_name=user_data.full_name.strip(),
        email=email,
        hashed_password=hash_password(user_data.password)
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return new_user


# 2. User login
@router.post("/login")
def login_user(
    user_data: UserLogin,
    response: Response,
    db: Session = Depends(get_db)
):

    email = str(user_data.email).lower()

    user = db.query(User).filter(
        User.email == email
    ).first()

    if not user or not verify_password(
        user_data.password,
        user.hashed_password
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password"
        )

    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Account is inactive"
        )

    access_token = create_access_token({
        "sub": user.email
    })

    response.set_cookie(
        key=COOKIE_NAME,
        value=access_token,
        httponly=True,
        secure=False,
        samesite="lax",
        max_age=30 * 60,
        path="/"
    )

    return {
        "message": "Login successful",
        "user": UserResponse.model_validate(user)
    }


# 3. Get current logged-in user
@router.get("/me", response_model=UserResponse)
def get_me(
    current_user: User = Depends(get_current_user)
):
    return current_user


# 4. User logout
@router.post("/logout")
def logout_user(response: Response):

    response.delete_cookie(
        key=COOKIE_NAME,
        httponly=True,
        secure=False,
        samesite="lax",
        path="/"
    )

    return {
        "message": "Logout successful"
    }


# 5. Request password reset
@router.post("/forgot-password")
def forgot_password(
    request: ForgotPasswordRequest,
    db: Session = Depends(get_db)
):

    email = str(request.email).lower()

    user = db.query(User).filter(
        User.email == email,
        User.is_active == True
    ).first()

    # Return the same response whether the account exists or not.
    generic_response = {
        "message": "If an account exists for this email, a password reset link will be sent."
    }

    if not user:
        return generic_response

    # Generate reset token
    raw_token, token_hash, expires_at = generate_reset_token()

    # Invalidate previous unused reset tokens
    db.query(PasswordResetToken).filter(
        PasswordResetToken.user_id == user.id,
        PasswordResetToken.used == False
    ).update(
        {"used": True},
        synchronize_session=False
    )

    # Save hashed token
    reset_record = PasswordResetToken(
        user_id=user.id,
        token_hash=token_hash,
        expires_at=expires_at,
        used=False
    )

    db.add(reset_record)
    db.commit()

    # Create frontend reset link
    query = urlencode({"token": raw_token})

    reset_url = f"{FRONTEND_URL}/reset-password?{query}"

    try:
        send_password_reset_email(
            to_email=user.email,
            reset_url=reset_url
        )

    except Exception:
        # Invalidate token if email delivery fails
        reset_record.used = True
        db.commit()

        raise HTTPException(
            status_code=503,
            detail="Unable to send password reset email. Please try again later."
        )

    return generic_response


# 6. Reset password
@router.post("/reset-password")
def reset_password(
    request: ResetPasswordRequest,
    db: Session = Depends(get_db)
):

    token_hash = hash_reset_token(request.token)

    reset_record = db.query(PasswordResetToken).filter(
        PasswordResetToken.token_hash == token_hash,
        PasswordResetToken.used == False
    ).first()

    if not reset_record:
        raise HTTPException(
            status_code=400,
            detail="Invalid or already used reset link."
        )

    if not is_reset_token_valid(reset_record.expires_at):
        raise HTTPException(
            status_code=400,
            detail="Password reset link has expired."
        )

    user = db.query(User).filter(
        User.id == reset_record.user_id,
        User.is_active == True
    ).first()

    if not user:
        raise HTTPException(
            status_code=400,
            detail="Invalid password reset request."
        )

    # Update password using existing password hashing function
    user.hashed_password = hash_password(request.new_password)

    # Mark token as used
    reset_record.used = True

    db.commit()

    return {
        "message": "Password has been reset successfully. Please log in with your new password."
    }
