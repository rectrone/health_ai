import os
from flask import Flask
from dotenv import load_dotenv
import google.generativeai as genai
from backend.database import init_db

# Load environment variables
load_dotenv()
genai.configure(api_key=os.getenv('GEMINI_API_KEY', '').strip())

def create_app():
    """Application factory for creating Flask app instance."""
    app = Flask(__name__,
                template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates'),
                static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static'))
    
    # Set secret key and max content length
    app.secret_key = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

    # Initialize database within application context
    with app.app_context():
        init_db()

    # Register blueprints for routing
    from backend.routes import auth_bp, main_bp, api_bp
    app.register_blueprint(auth_bp, url_prefix='/auth')
    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp, url_prefix='/api')

    return app

# Create and run the application
if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000)
