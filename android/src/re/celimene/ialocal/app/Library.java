package re.celimene.ialocal.app;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.Charset;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Bibliotheque locale : documents et skills Markdown en stockage
 * interne de l'app (persistance entre lancements, aucune
 * permission). Plafonds stricts, noms assainis, aucun chemin
 * fourni par l'exterieur n'est utilise tel quel.
 */
public final class Library {

    public static final long MAX_FILE_BYTES = 512L * 1024L;
    public static final long MAX_TOTAL_BYTES = 20L * 1024L * 1024L;
    public static final int MAX_FILES = 200;
    private static final Charset UTF8 = Charset.forName("UTF-8");

    private final File docsDir;
    private final File skillsDir;

    public Library(File filesDir) {
        File root = new File(filesDir, "library");
        docsDir = new File(root, "docs");
        skillsDir = new File(root, "skills");
        docsDir.mkdirs();
        skillsDir.mkdirs();
    }

    private File dir(boolean skill) { return skill ? skillsDir : docsDir; }

    public List<String> list(boolean skill) {
        List<String> out = new ArrayList<String>();
        File[] files = dir(skill).listFiles();
        if (files != null) {
            for (File f : files) {
                if (f.isFile() && !f.getName().endsWith(".tmp"))
                    out.add(f.getName());
            }
        }
        Collections.sort(out);
        return out;
    }

    public long totalBytes() {
        long total = 0;
        for (boolean skill : new boolean[] { false, true }) {
            File[] files = dir(skill).listFiles();
            if (files != null)
                for (File f : files) if (f.isFile()) total += f.length();
        }
        return total;
    }

    /** Nom sur : basename, caracteres restreints, extension .md/.txt. */
    public static String sanitizeName(String raw) {
        String name = raw == null ? "" : raw.trim();
        int slash = Math.max(name.lastIndexOf('/'), name.lastIndexOf('\\'));
        if (slash >= 0) name = name.substring(slash + 1);
        name = name.replaceAll("[^A-Za-z0-9._-]+", "_");
        while (name.startsWith(".")) name = name.substring(1);
        if (name.isEmpty()) name = "document";
        String lower = name.toLowerCase(java.util.Locale.FRANCE);
        if (!lower.endsWith(".md") && !lower.endsWith(".txt")
                && !lower.endsWith(".markdown"))
            name = name + ".md";
        if (name.length() > 80) {
            String ext = name.substring(name.lastIndexOf('.'));
            name = name.substring(0, 80 - ext.length()) + ext;
        }
        return name;
    }

    private File uniqueFile(boolean skill, String name) {
        File f = new File(dir(skill), name);
        if (!f.exists()) return f;
        int dot = name.lastIndexOf('.');
        String base = dot > 0 ? name.substring(0, dot) : name;
        String ext = dot > 0 ? name.substring(dot) : "";
        for (int i = 2; i < 1000; i++) {
            f = new File(dir(skill), base + "-" + i + ext);
            if (!f.exists()) return f;
        }
        return null;
    }

    /**
     * Lit un flux SAF en le plafonnant, rejette binaire/vide/trop
     * gros, ecrit en interne via temporaire + renommage.
     * Retourne le nom stocke, ou leve Exception avec message FR.
     */
    public String importStream(boolean skill, String displayName,
                               InputStream in) throws Exception {
        if (list(skill).size() >= MAX_FILES)
            throw new Exception("bibliotheque pleine (" + MAX_FILES
                    + " fichiers max)");
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        byte[] chunk = new byte[32768];
        long done = 0;
        int n;
        while (done <= MAX_FILE_BYTES
                && (n = in.read(chunk, 0, (int) Math.min(chunk.length,
                        MAX_FILE_BYTES + 1 - done))) > 0) {
            buf.write(chunk, 0, n);
            done += n;
        }
        if (done > MAX_FILE_BYTES)
            throw new Exception(displayName + " : plus de 512 Ko, rejete");
        if (done == 0)
            throw new Exception(displayName + " : fichier vide, rejete");
        if (totalBytes() + done > MAX_TOTAL_BYTES)
            throw new Exception("bibliotheque pleine (20 Mo max)");
        byte[] bytes = buf.toByteArray();
        for (byte b : bytes)
            if (b == 0)
                throw new Exception(displayName
                        + " : contenu binaire, texte/Markdown seulement");
        String text = new String(bytes, UTF8);
        return save(skill, displayName, text);
    }

    /** Sauvegarde texte (import ou skill cree), nom unique. */
    public String save(boolean skill, String displayName, String text)
            throws Exception {
        if (text == null || text.trim().isEmpty())
            throw new Exception("contenu vide, rien a enregistrer");
        byte[] bytes = text.getBytes(UTF8);
        if (bytes.length > MAX_FILE_BYTES)
            throw new Exception("plus de 512 Ko, rejete");
        if (list(skill).size() >= MAX_FILES)
            throw new Exception("bibliotheque pleine (" + MAX_FILES
                    + " fichiers max)");
        if (totalBytes() + bytes.length > MAX_TOTAL_BYTES)
            throw new Exception("bibliotheque pleine (20 Mo max)");
        File dest = uniqueFile(skill, sanitizeName(displayName));
        if (dest == null) throw new Exception("nom deja pris trop de fois");
        File tmp = new File(dir(skill), dest.getName() + ".tmp");
        FileOutputStream out = new FileOutputStream(tmp);
        try { out.write(bytes); } finally { out.close(); }
        if (!tmp.renameTo(dest)) {
            tmp.delete();
            throw new Exception("ecriture impossible");
        }
        return dest.getName();
    }

    /** Sauvegarde en ecrasant le fichier du meme nom (contexte.md). */
    public String saveOverwrite(boolean skill, String displayName,
                                String text) throws Exception {
        if (text == null || text.trim().isEmpty())
            throw new Exception("contenu vide, rien a enregistrer");
        byte[] bytes = text.getBytes(UTF8);
        if (bytes.length > MAX_FILE_BYTES)
            throw new Exception("plus de 512 Ko, rejete");
        String name = sanitizeName(displayName);
        File dest = new File(dir(skill), name);
        long replaced = dest.isFile() ? dest.length() : 0;
        if (totalBytes() - replaced + bytes.length
                > MAX_TOTAL_BYTES)
            throw new Exception("bibliotheque pleine (20 Mo max)");
        File tmp = new File(dir(skill), name + ".tmp");
        FileOutputStream out = new FileOutputStream(tmp);
        try { out.write(bytes); } finally { out.close(); }
        if (dest.exists()) dest.delete();
        if (!tmp.renameTo(dest)) {
            tmp.delete();
            throw new Exception("ecriture impossible");
        }
        return name;
    }

    public String read(boolean skill, String name) throws Exception {
        File f = new File(dir(skill), sanitizeName(name));
        if (!f.isFile()) throw new Exception("introuvable : " + name);
        if (f.length() > MAX_FILE_BYTES)
            throw new Exception("trop gros : " + name);
        InputStream in = new FileInputStream(f);
        try {
            ByteArrayOutputStream buf = new ByteArrayOutputStream();
            byte[] chunk = new byte[32768];
            int n;
            while ((n = in.read(chunk)) > 0) buf.write(chunk, 0, n);
            return new String(buf.toByteArray(), UTF8);
        } finally { in.close(); }
    }

    public boolean delete(boolean skill, String name) {
        File f = new File(dir(skill), sanitizeName(name));
        return f.isFile() && f.delete();
    }

    /** Slug sur pour un nom de skill cree. */
    public static String slug(String raw) {
        String s = raw == null ? "" : raw.toLowerCase(java.util.Locale.FRANCE);
        s = java.text.Normalizer.normalize(s, java.text.Normalizer.Form.NFD)
                .replaceAll("\\p{M}+", "")
                .replaceAll("[^a-z0-9]+", "-")
                .replaceAll("^-+|-+$", "");
        if (s.isEmpty()) s = "skill";
        if (s.length() > 60) s = s.substring(0, 60);
        return s + ".md";
    }
}
