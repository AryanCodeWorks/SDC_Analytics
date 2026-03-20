"""
Schema filtering utility module for extracting PUML and metadata for selected tables.

Provides functionality to extract only the specified tables' PUML diagrams and metadata,
allowing for focused LLM prompts when users select specific tables.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def extract_puml_entities(puml_file_path: str, table_names: List[str]) -> str:
    """
    Extracts entities from a PUML file for specified tables and creates a new PUML schema.
    
    Args:
        puml_file_path: Path to the source .puml file
        table_names: List of table/entity names to extract
    
    Returns:
        PUML schema as a string containing only the specified entities
    """
    if not Path(puml_file_path).exists():
        raise FileNotFoundError(f"PUML file not found: {puml_file_path}")
    
    with open(puml_file_path, 'r', encoding='utf-8') as f:
        puml_content = f.read()
    
    # Extract header (everything before first entity)
    header_match = re.search(r'@startuml(.*?)(?=entity|\Z)', puml_content, re.DOTALL)
    header = '@startuml' + header_match.group(1) if header_match else '@startuml\n'
    
    # Extract all entities
    entity_pattern = r'entity\s+(\w+)\s*\{([^}]+)\}'
    entities = {}
    
    for match in re.finditer(entity_pattern, puml_content, re.DOTALL):
        entity_name = match.group(1)
        entity_body = match.group(2)
        entities[entity_name] = entity_body
    
    # Extract relationships section
    # Look for relationships between entities (using PlantUML relationship syntax)
    relationships_pattern = r'(?:\'.*?RELATIONSHIPS|\'.*?Relationships|\'.*?relationships)(.*?)(?=\'|@enduml)'
    relationships_match = re.search(relationships_pattern, puml_content, re.DOTALL | re.IGNORECASE)
    relationships_section = relationships_match.group(1) if relationships_match else ""
    
    # Filter relationships to only include those with specified tables
    table_set = set(table_names)
    filtered_relationships = []
    
    for line in relationships_section.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith("'"):
            continue
        
        # Extract table names from relationship lines
        # Handles patterns like: Table1 ||--o{ Table2
        parts = re.split(r'\s*\|\|--|o\{|\s*\|o--\|\||\s*}o--\|\|', line)
        if len(parts) >= 2:
            entity1 = parts[0].strip()
            entity2 = parts[-1].strip() if len(parts) > 1 else ""
            
            # Only include if both entities are in selection OR relationship involves selected table
            if (entity1 in table_set and entity2 in table_set) or \
               (entity1 in table_set or entity2 in table_set):
                filtered_relationships.append(line)
    
    # Build new PUML
    puml_lines = [header.rstrip()]
    
    # Add filtered entities
    for table_name in table_names:
        if table_name in entities:
            puml_lines.append(f'\nentity {table_name} {{')
            puml_lines.append(entities[table_name])
            puml_lines.append('}')
    
    # Add relationships section if any exist
    if filtered_relationships:
        puml_lines.append('\n\' --------------- RELATIONSHIPS ---------------')
        puml_lines.extend(filtered_relationships)
    
    puml_lines.append('\n@enduml')
    
    return '\n'.join(puml_lines)


def extract_metadata(metadata_file_path: str, table_names: List[str]) -> Dict:
    """
    Extracts metadata for specified tables from a metadata JSON file.
    
    Args:
        metadata_file_path: Path to the source metadata.json file
        table_names: List of table names to extract metadata for
    
    Returns:
        Dictionary containing metadata for only the specified tables
    """
    if not Path(metadata_file_path).exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file_path}")
    
    with open(metadata_file_path, 'r', encoding='utf-8') as f:
        full_metadata = json.load(f)
    
    filtered_metadata = {}
    
    for table_name in table_names:
        if table_name in full_metadata:
            filtered_metadata[table_name] = full_metadata[table_name]
    
    return filtered_metadata


def process_tables(table_array: List[str], 
                  puml_file_path: Optional[str] = None, 
                  metadata_file_path: Optional[str] = None,
                  output_puml_path: Optional[str] = None,
                  output_metadata_path: Optional[str] = None) -> Tuple[str, Dict]:
    """
    Main function to process tables: extract PUML schema and metadata for specified tables.
    
    Args:
        table_array: List of table names to process
        puml_file_path: Path to the source .puml file (default: looks in current directory)
        metadata_file_path: Path to the source metadata.json file (default: looks in current directory)
        output_puml_path: Optional path to save the filtered PUML file
        output_metadata_path: Optional path to save the filtered metadata file
    
    Returns:
        Tuple containing:
        - Filtered PUML schema as string
        - Filtered metadata as dictionary
    
    Raises:
        FileNotFoundError: If input files cannot be found
        ValueError: If table_array is empty
    
    Example:
        >>> arr = ["division_audit", "email_action_audit", "email_action_reference"]
        >>> puml_schema, metadata = process_tables(arr)
        >>> print(puml_schema)  # Prints PUML for only these 3 tables
        >>> print(metadata)     # Prints metadata for only these 3 tables
    """
    
    if not table_array:
        raise ValueError("table_array cannot be empty")
    
    # Set default file paths if not provided
    if puml_file_path is None:
        puml_file_path = str(Path(__file__).parent / 'database_schema.puml')
    
    if metadata_file_path is None:
        metadata_file_path = str(Path(__file__).parent / 'metadata.json')
    
    # Validate that input files exist
    if not Path(puml_file_path).exists():
        raise FileNotFoundError(f"PUML file not found: {puml_file_path}")
    
    if not Path(metadata_file_path).exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file_path}")
    
    # Extract PUML and metadata
    puml_schema = extract_puml_entities(puml_file_path, table_array)
    metadata = extract_metadata(metadata_file_path, table_array)
    
    # Save outputs if paths provided
    if output_puml_path:
        with open(output_puml_path, 'w', encoding='utf-8') as f:
            f.write(puml_schema)
        print(f"PUML schema saved to: {output_puml_path}")
    
    if output_metadata_path:
        with open(output_metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
        print(f"Metadata saved to: {output_metadata_path}")
    
    return puml_schema, metadata


if __name__ == "__main__":
    # Test with sample data
    arr = ["division_audit", "email_action_audit", "email_action_reference"]
    
    try:
        # Get filtered schema and metadata
        puml_schema, metadata = process_tables(arr)
        
        print("=" * 80)
        print("FILTERED PUML SCHEMA:")
        print("=" * 80)
        print(puml_schema)
        
        print("\n" + "=" * 80)
        print("FILTERED METADATA:")
        print("=" * 80)
        print(json.dumps(metadata, indent=2))
    except Exception as e:
        print(f"Error: {e}")
