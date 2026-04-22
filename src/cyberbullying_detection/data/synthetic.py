"""Synthetic data generation for cyberbullying detection research."""

import random
from typing import List, Dict, Tuple, Optional
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """Generate synthetic cyberbullying detection datasets for research purposes."""
    
    def __init__(self, seed: int = 42):
        """Initialize the synthetic data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        self._setup_templates()
    
    def _setup_templates(self) -> None:
        """Set up message templates for synthetic data generation."""
        
        # Cyberbullying message templates (harmful content)
        self.bullying_templates = [
            # Direct insults and attacks
            "You're so {adjective} and {insult}.",
            "Nobody likes you, {target}.",
            "You're the worst {role} I've ever seen.",
            "Why are you even here? You're {insult}.",
            "Go {action} somewhere else, {target}.",
            "You're such a {insult}. Just {action} already.",
            "I can't believe how {adjective} you are.",
            "You should just {action} and save us all the trouble.",
            "You're {insult} and everyone knows it.",
            "Why don't you {action}? Nobody wants you here.",
            
            # Threats and intimidation
            "You better {action} or else.",
            "I'm going to {threat} you if you don't {action}.",
            "Watch your back, {target}.",
            "You're going to regret this, {target}.",
            "I'll make sure you {consequence}.",
            
            # Exclusion and social manipulation
            "Everyone thinks you're {insult}.",
            "You're not welcome here, {target}.",
            "We don't want {target} in our group.",
            "You're ruining everything for everyone.",
            "Can we just {action} {target} already?",
            
            # Appearance-based bullying
            "You're so {appearance} it's disgusting.",
            "How can you even show your {body_part} in public?",
            "You look like a {comparison}.",
            "Your {body_part} is {appearance}.",
            
            # Ability-based bullying
            "You're terrible at {skill}.",
            "Why do you even try? You'll never be good at {skill}.",
            "You're so {ability} it's embarrassing.",
            "Give up on {skill}, you're hopeless.",
        ]
        
        # Normal/positive message templates
        self.normal_templates = [
            # Encouragement and support
            "Great job on {achievement}!",
            "You're doing really well with {skill}.",
            "Keep up the good work!",
            "I'm proud of you for {action}.",
            "You're getting better at {skill}.",
            "That was an awesome {achievement}!",
            "You're really improving at {skill}.",
            "Nice work on {task}!",
            "You're making great progress.",
            "Well done, {target}!",
            
            # Social interaction
            "Let's {activity} together!",
            "Thanks for {action} earlier.",
            "I appreciate your help with {task}.",
            "You're a great {role}.",
            "I'm glad you're here.",
            "Let's team up for {activity}.",
            "You're fun to {activity} with.",
            "Thanks for being such a good {role}.",
            "I enjoy {activity} with you.",
            "You're a valuable member of our team.",
            
            # Questions and discussion
            "What do you think about {topic}?",
            "How did you learn to {skill}?",
            "Can you help me with {task}?",
            "What's your favorite {category}?",
            "How was your {time_period}?",
            "What are you working on?",
            "Do you want to {activity}?",
            "Have you tried {activity}?",
            "What's new with you?",
            "How are things going?",
            
            # Casual conversation
            "That's interesting!",
            "I see what you mean.",
            "Good point!",
            "I agree with you.",
            "That makes sense.",
            "I hadn't thought of that.",
            "That's a great idea!",
            "I like that approach.",
            "Sounds good to me.",
            "Let me know how it goes.",
        ]
        
        # Word banks for template filling
        self.word_banks = {
            'adjective': ['ugly', 'stupid', 'pathetic', 'worthless', 'disgusting', 'annoying', 'useless', 'terrible'],
            'insult': ['loser', 'idiot', 'moron', 'freak', 'weirdo', 'jerk', 'scum', 'trash'],
            'target': ['you', 'loser', 'idiot', 'freak', 'weirdo', 'jerk'],
            'action': ['leave', 'quit', 'disappear', 'go away', 'shut up', 'stop talking'],
            'role': ['player', 'person', 'student', 'teammate', 'friend'],
            'threat': ['hurt', 'get', 'destroy', 'ruin', 'expose'],
            'consequence': ['pay for this', 'regret this', 'suffer'],
            'appearance': ['ugly', 'gross', 'disgusting', 'hideous', 'repulsive'],
            'body_part': ['face', 'hair', 'body', 'clothes', 'style'],
            'comparison': ['monster', 'freak', 'alien', 'disaster'],
            'skill': ['this game', 'math', 'sports', 'art', 'music', 'writing'],
            'ability': ['bad', 'terrible', 'awful', 'hopeless'],
            'achievement': ['that play', 'your work', 'the project', 'your performance'],
            'task': ['the assignment', 'the project', 'that problem', 'the task'],
            'activity': ['play', 'work', 'study', 'hang out', 'chat'],
            'topic': ['the new movie', 'the game', 'the project', 'the assignment'],
            'category': ['movie', 'game', 'book', 'song', 'food'],
            'time_period': ['day', 'week', 'weekend', 'vacation'],
        }
    
    def generate_message(self, is_bullying: bool) -> str:
        """Generate a single synthetic message.
        
        Args:
            is_bullying: Whether to generate a bullying or normal message
            
        Returns:
            Generated message string
        """
        if is_bullying:
            template = random.choice(self.bullying_templates)
        else:
            template = random.choice(self.normal_templates)
        
        # Fill in template variables
        message = template
        for key, values in self.word_banks.items():
            placeholder = f"{{{key}}}"
            if placeholder in message:
                message = message.replace(placeholder, random.choice(values))
        
        return message
    
    def generate_dataset(
        self, 
        n_samples: int = 1000,
        bullying_ratio: float = 0.3,
        include_metadata: bool = True
    ) -> pd.DataFrame:
        """Generate a synthetic cyberbullying detection dataset.
        
        Args:
            n_samples: Total number of samples to generate
            bullying_ratio: Proportion of bullying messages (0.0 to 1.0)
            include_metadata: Whether to include additional metadata columns
            
        Returns:
            DataFrame with messages and labels
        """
        n_bullying = int(n_samples * bullying_ratio)
        n_normal = n_samples - n_bullying
        
        messages = []
        labels = []
        
        # Generate bullying messages
        for _ in range(n_bullying):
            messages.append(self.generate_message(is_bullying=True))
            labels.append(1)
        
        # Generate normal messages
        for _ in range(n_normal):
            messages.append(self.generate_message(is_bullying=False))
            labels.append(0)
        
        # Create DataFrame
        data = {
            'message': messages,
            'label': labels,
        }
        
        if include_metadata:
            # Add synthetic metadata
            data.update({
                'user_id': [f"user_{random.randint(1000, 9999)}" for _ in range(n_samples)],
                'timestamp': [f"2024-{random.randint(1, 12):02d}-{random.randint(1, 28):02d} {random.randint(0, 23):02d}:{random.randint(0, 59):02d}" for _ in range(n_samples)],
                'platform': [random.choice(['chat', 'forum', 'social_media', 'gaming']) for _ in range(n_samples)],
                'message_length': [len(msg) for msg in messages],
            })
        
        df = pd.DataFrame(data)
        
        # Shuffle the dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        logger.info(f"Generated synthetic dataset: {len(df)} samples ({n_bullying} bullying, {n_normal} normal)")
        
        return df
    
    def generate_balanced_dataset(self, n_samples_per_class: int = 500) -> pd.DataFrame:
        """Generate a balanced dataset with equal numbers of each class.
        
        Args:
            n_samples_per_class: Number of samples per class
            
        Returns:
            Balanced DataFrame
        """
        return self.generate_dataset(
            n_samples=n_samples_per_class * 2,
            bullying_ratio=0.5,
            include_metadata=True
        )
    
    def save_dataset(self, df: pd.DataFrame, filepath: str) -> None:
        """Save dataset to file.
        
        Args:
            df: DataFrame to save
            filepath: Path to save the file
        """
        if filepath.endswith('.csv'):
            df.to_csv(filepath, index=False)
        elif filepath.endswith('.parquet'):
            df.to_parquet(filepath, index=False)
        else:
            raise ValueError("Unsupported file format. Use .csv or .parquet")
        
        logger.info(f"Dataset saved to {filepath}")
